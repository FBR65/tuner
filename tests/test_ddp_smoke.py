import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tuner.train import DDP_SMOKE_SCRIPT as SMOKE_SCRIPT


@pytest.mark.integration
def test_two_rank_gloo_smoke(tmp_path):
    """The real launcher, two processes, one checkpoint from rank 0 (A6d/A6e)."""
    script = tmp_path / "smoke.py"
    script.write_text(SMOKE_SCRIPT)
    port = 29591
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc-per-node=2",
        f"--master-port={port}",
        "--standalone",
        str(script),
    ]
    env = {**os.environ, "SMOKE_OUT": str(tmp_path)}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["world"] == 2
    assert result["rank"] == 0
    assert len(result["order"]) == 16
    assert (tmp_path / "ckpt.pt").exists()
    assert "error" not in proc.stderr.lower() or "0 errors" in proc.stderr.lower()
