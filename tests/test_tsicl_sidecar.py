"""TS-ICL sidecar plumbing (no model load: fast)."""

import io
import subprocess

import numpy as np
import pytest

from tsbench.config import ROOT
from tsbench.models.tsicl import SERVER, env_python
from tsbench.models.tsicl_server import read_frame, write_frame


def test_frames_round_trip_and_eof():
    buf = io.BytesIO()
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_frame(buf, {"op": "forecast", "items": [{"target": a}]})
    write_frame(buf, {"op": "close"})
    buf.seek(0)
    first = read_frame(buf)
    np.testing.assert_array_equal(first["items"][0]["target"], a)
    assert read_frame(buf) == {"op": "close"}
    assert read_frame(buf) is None  # clean EOF between frames


def test_truncated_frame_raises():
    buf = io.BytesIO()
    write_frame(buf, {"x": 1})
    buf = io.BytesIO(buf.getvalue()[:-2])
    with pytest.raises(EOFError):
        read_frame(buf)


def test_missing_env_says_how_to_create_it():
    with pytest.raises(RuntimeError, match="uv sync --project envs/does-not-exist"):
        env_python("envs/does-not-exist")


@pytest.mark.skipif(not (ROOT / "envs/tsicl/.venv/bin/python").exists(), reason="envs/tsicl not set up")
def test_sidecar_reports_errors_and_closes():
    proc = subprocess.Popen([str(env_python("envs/tsicl")), "-I", str(SERVER)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None and proc.stdout is not None
    write_frame(proc.stdin, {"op": "forecast", "items": []})
    resp = read_frame(proc.stdout)
    assert resp["ok"] is False and "forecast before init" in resp["error"]
    write_frame(proc.stdin, {"op": "close"})
    assert read_frame(proc.stdout) == {"ok": True}
    assert proc.wait(timeout=30) == 0
