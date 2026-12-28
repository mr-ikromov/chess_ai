import os
import sys
import torch
import pytest
import shutil
import socket
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

@pytest.mark.skipif(shutil.which("torchrun", path=os.path.dirname(sys.executable)) is None,
                    reason="torchrun yo'q")
def test_two_processes_train_together(tmp_path):
    ck = tmp_path / "ck"
    cmd = [os.path.join(os.path.dirname(sys.executable), "torchrun"), "--nproc_per_node", "2",
           "--master_port", str(_free_port()), "train.py", "--device", "cpu",
           "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
           "--games-per-iter", "4", "--parallel", "2", "--sims", "4",
           "--min-buffer", "40", "--replay-ratio", "1", "--batch-size", "8",
                      "--iterations", "2", "--ckpt-dir", str(ck), "--log-dir", "none"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "OMP_NUM_THREADS": "2"})
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-2000:]
    assert out.count("DDP yoqildi") == 2
    assert out.count("[METRICS]") == 2, "faqat bosh jarayon hisobot berishi kerak"
    steps = [int(line.split("steps=")[1].split()[0]) for line in out.splitlines()
             if line.startswith("[METRICS]")]
    assert sum(steps) > 0, "trening qadami bo'lmadi"
    names = " ".join(os.listdir(ck / "data"))
    assert "-r0-" in names and "-r1-" in names, names
    ckpt = torch.load(ck / "latest.pt", weights_only=True)
    assert ckpt["meta"]["iter"] == 2
