"""TS-ICL inference sidecar.

Runs in the separate environment `envs/tsicl` (tsicl 0.3.0 needs torch<2.10, the main env has a newer torch), started
by `tsbench.models.tsicl:TSICLAdapter` as `envs/tsicl/.venv/bin/python -I tsicl_server.py`. It imports nothing from
tsbench and never sees the dataset: the adapter sends already truncated contexts.

Protocol on stdin/stdout: frames of an 8-byte big-endian length followed by a pickle (both ends are our own code).
  {"op": "init", hf_id, revision, checkpoint, threads, inference}  -> {"ok": True, "info": {...}}
  {"op": "forecast", items, horizon, levels, context_length, batch_size, tta}
                                                                   -> {"ok": True, "quantiles": [(H, Q) arrays]}
  {"op": "close"}                                                  -> {"ok": True}, then exit
Any error -> {"ok": False, "error": <traceback>}. Library prints go to stderr so they cannot corrupt the protocol.
The framing helpers at module level import only the standard library, so the adapter can reuse them.
"""

from __future__ import annotations

import os
import pickle
import struct
import sys
import traceback
from typing import IO, Any

_HDR = struct.Struct(">Q")


def write_frame(f: IO[bytes], obj: Any) -> None:
    data = pickle.dumps(obj, protocol=5)
    f.write(_HDR.pack(len(data)) + data)
    f.flush()


def _read_exact(f: IO[bytes], n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError(f"pipe closed after {len(buf)} of {n} bytes")
        buf += chunk
    return bytes(buf)


def read_frame(f: IO[bytes]) -> Any | None:
    """Next object, or None when the other side closed the pipe between frames."""
    hdr = f.read(_HDR.size)
    if not hdr:
        return None
    if len(hdr) < _HDR.size:
        hdr += _read_exact(f, _HDR.size - len(hdr))
    return pickle.loads(_read_exact(f, _HDR.unpack(hdr)[0]))


def _init(req: dict) -> tuple[Any, dict]:
    import numpy as np
    import torch
    from importlib.metadata import version

    from huggingface_hub import hf_hub_download
    from tsicl import TSICL

    torch.set_num_threads(int(req["threads"]))
    path = hf_hub_download(req["hf_id"], req["checkpoint"], revision=req["revision"])
    # TSICL(model_path=...) unpickles the file with weights_only=False: check first that it holds tensors and plain
    # containers only (this raises on anything else).
    torch.load(path, map_location="cpu", weights_only=True)
    model = TSICL(model_path=path, allow_auto_download=False, inference=req["inference"])
    head = model.forecaster.tf_icl
    levels = np.linspace(head.start_quantile, head.end_quantile, head.nb_quantiles)
    info = {
        "tsicl": version("tsicl"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "checkpoint": req["checkpoint"],
        "max_context_length": int(model.max_context_length),
        "max_target_length": int(model.max_target_length),
        "quantile_levels": [round(float(q), 4) for q in levels],
        "inference": model.inference,
        "inference_options": dict(model.inference_options),
        "detrend_threshold": model.detrend_threshold,
        "constant_std_to_one": model.constant_std_to_one,
        "num_threads": torch.get_num_threads(),
    }
    return model, info


def _forecast(model: Any, req: dict) -> list:
    import numpy as np
    import torch

    with torch.inference_mode():
        _, q = model.forecast(
            req["items"],
            prediction_length=int(req["horizon"]),
            quantile_levels=list(req["levels"]),
            context_length=int(req["context_length"]),
            batch_size=int(req["batch_size"]),
            device="cpu",
            squeeze_output=False,
            tta=req["tta"],
        )
    out = []
    for i in range(len(req["items"])):
        arr = q[i].float().numpy()  # (n_variates=1, H, Q)
        assert arr.shape == (1, int(req["horizon"]), len(req["levels"])), arr.shape
        out.append(np.ascontiguousarray(arr[0], dtype=np.float64))
    return out


def main() -> None:
    proto_in = sys.stdin.buffer
    proto_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # prints (also from C code) -> stderr
    sys.stdout = sys.stderr
    model = None
    while (req := read_frame(proto_in)) is not None:
        op = req.get("op")
        try:
            if op == "init":
                model, info = _init(req)
                resp: dict = {"ok": True, "info": info}
            elif op == "forecast":
                if model is None:
                    raise RuntimeError("forecast before init")
                resp = {"ok": True, "quantiles": _forecast(model, req)}
            elif op == "close":
                write_frame(proto_out, {"ok": True})
                return
            else:
                raise ValueError(f"unknown op {op!r}")
        except Exception:
            resp = {"ok": False, "error": traceback.format_exc()}
        write_frame(proto_out, resp)


if __name__ == "__main__":
    main()
