"""TS-ICL adapter (EDF `tsicl` package, TSICL.forecast), via an inference sidecar in its own environment.

`tsicl` 0.3.0 requires torch<2.10, which conflicts with the main environment. The adapter therefore starts
`tsicl_server.py` with the Python of `envs/tsicl` (set up with `uv sync --project envs/tsicl`) and exchanges numpy
arrays with it over a pipe. Truncation, grouping and the Forecast objects stay here, so the rest of the benchmark
(runner, leakage/determinism gates, retime) sees an ordinary in-process adapter.
"""

from __future__ import annotations

import subprocess
import weakref
from pathlib import Path

import numpy as np
import torch

from tsbench.config import ROOT
from tsbench.models.base import BaseAdapter, Forecast, ForecastTask
from tsbench.models.tsicl_server import read_frame, write_frame

SERVER = Path(__file__).with_name("tsicl_server.py")


def env_python(env_dir: str) -> Path:
    py = ROOT / env_dir / ".venv" / "bin" / "python"
    if not py.exists():
        raise RuntimeError(f"TS-ICL runs in its own environment, not found at {py}: run `uv sync --project {env_dir}`")
    return py


def _shutdown(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        assert proc.stdin is not None
        write_frame(proc.stdin, {"op": "close"})
        proc.stdin.close()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
        proc.wait()


class TSICLAdapter(BaseAdapter):
    def load(self, params: dict, device: str) -> None:
        super().load(params, device)
        if device != "cpu":
            raise ValueError(f"TS-ICL adapter runs on cpu only (got {device!r})")
        py = env_python(str(self.params.get("env", "envs/tsicl")))
        # stderr is inherited: library messages land in the worker log
        self.proc = subprocess.Popen([str(py), "-I", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._finalizer = weakref.finalize(self, _shutdown, self.proc)
        self.info = self._call({
            "op": "init",
            "hf_id": self.card.source["hf_id"],
            "revision": self.card.revision,
            "checkpoint": self.params["checkpoint"],
            "threads": torch.get_num_threads(),  # the runner set it before load
            "inference": self.params.get("inference", "fast"),
        })["info"]
        self.levels = [round(float(q), 4) for q in self.card.outputs.levels]
        if self.info["quantile_levels"] != self.levels:
            raise RuntimeError(f"card levels differ from the checkpoint head: {self.info['quantile_levels']}")
        if self.info["max_context_length"] != self.card.max_context:
            raise RuntimeError(f"card max_context {self.card.max_context} != checkpoint {self.info['max_context_length']}")
        if self.info["max_target_length"] != self.card.max_horizon_per_pass:
            raise RuntimeError(f"card max_horizon_per_pass != checkpoint {self.info['max_target_length']}")
        self.batch_size = int(self.params.get("batch_size", 64))
        self.tta = str(self.params.get("tta", "lite"))

    def _call(self, req: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        try:
            write_frame(self.proc.stdin, req)
            resp = read_frame(self.proc.stdout)
        except (BrokenPipeError, EOFError) as e:
            raise RuntimeError(f"TS-ICL sidecar died (exit code {self.proc.poll()})") from e
        if resp is None:
            raise RuntimeError(f"TS-ICL sidecar closed the pipe (exit code {self.proc.poll()})")
        if not resp["ok"]:
            raise RuntimeError(f"TS-ICL sidecar error ({req['op']}):\n{resp['error']}")
        return resp

    def predict(self, batch: list[ForecastTask]) -> list[Forecast]:
        max_ctx = self.card.max_context
        assert max_ctx is not None
        items, fed = [], []
        for t in batch:
            n = min(len(t.context), max_ctx)  # truncate ourselves so "effective" is what we feed
            target = t.context.to_numpy(dtype=np.float32)[-n:]
            item: dict = {"target": target}
            if t.past_covariates is not None:
                assert t.future_covariates is not None
                item["past_covariates"] = {
                    c: t.past_covariates[c].to_numpy(dtype=np.float32)[-n:] for c in t.past_covariates
                }
                item["future_covariates"] = {
                    c: t.future_covariates[c].to_numpy(dtype=np.float32) for c in t.future_covariates
                }
            items.append(item)
            fed.append((len(target), int(np.isfinite(target).sum())))
        # Tasks in a chunk share the horizon except on DST days; group by horizon.
        out: list[Forecast | None] = [None] * len(batch)
        for h in sorted({t.horizon for t in batch}):
            ids = [i for i, t in enumerate(batch) if t.horizon == h]
            qs = self._call({
                "op": "forecast",
                "items": [items[i] for i in ids],
                "horizon": h,
                "levels": self.levels,
                "context_length": max_ctx,
                "batch_size": self.batch_size,
                "tta": self.tta,
            })["quantiles"]
            for i, arr in zip(ids, qs):
                assert arr.shape == (h, len(self.levels)), arr.shape
                out[i] = Forecast(
                    index=batch[i].horizon_index,
                    quantiles={q: arr[:, k] for k, q in enumerate(self.levels)},
                    effective_context=fed[i][0],
                    context_finite=fed[i][1],
                )
        return out  # type: ignore[return-value]

    def close(self) -> None:
        self._finalizer()

    def runtime_info(self) -> dict:
        return {"sidecar": self.info, "tta": self.tta}
