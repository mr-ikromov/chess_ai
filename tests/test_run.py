import os
import sys
import pytest
import hashlib
import subprocess
from tools import run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def put(path, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)

def ckpt(work, data: bytes, good: bool = True) -> None:
    put(os.path.join(work, "latest.pt"), data)
    digest = hashlib.sha256(data if good else b"boshqa").hexdigest()
    put(os.path.join(work, "latest.pt.sha256"), digest.encode())

def read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def test_sync_keeps_the_previous_copy_and_the_lesson_position(tmp_path):
    work, backup = str(tmp_path / "ish"), str(tmp_path / "zaxira")
    ckpt(work, b"birinchi")
    put(os.path.join(work, "data", "0000000001-r0-selfplay.chunk"), b"o'yin")
    put(os.path.join(work, "data", "0000000002-r0-selfplay.chunk.tmp"), b"yarim")
    put(os.path.join(work, "darslik-0.json"), b'{"jami": 5}')
    assert run.sync(work, backup, "t")
    assert read(os.path.join(backup, "latest.pt")) == b"birinchi"
    assert read(os.path.join(backup, "darslik-0.json")) == b'{"jami": 5}'
    assert sorted(os.listdir(os.path.join(backup, "data"))) == ["0000000001-r0-selfplay.chunk"]
    ckpt(work, b"ikkinchi")
    os.remove(os.path.join(work, "data", "0000000001-r0-selfplay.chunk"))
    assert run.sync(work, backup, "t")
    assert read(os.path.join(backup, "latest.pt")) == b"ikkinchi"
    assert read(os.path.join(backup, "latest.prev.pt")) == b"birinchi"
    assert os.listdir(os.path.join(backup, "data")) == []
    ckpt(work, b"yarim", good=False)
    assert not run.sync(work, backup, "t")
    assert read(os.path.join(backup, "latest.pt")) == b"ikkinchi"

def test_restore_brings_back_everything_sync_wrote(tmp_path):
    work, backup = str(tmp_path / "ish"), str(tmp_path / "zaxira")
    assert not run.restore(work, backup, "t")
    ckpt(work, b"holat")
    put(os.path.join(work, "data", "0000000001-r0-selfplay.chunk"), b"o'yin")
    put(os.path.join(work, "darslik-1.json"), b'{"jami": 7}')
    run.sync(work, backup, "t")
    fresh = str(tmp_path / "yangi")
    assert run.restore(fresh, backup, "t")
    assert read(os.path.join(fresh, "latest.pt")) == b"holat"
    assert read(os.path.join(fresh, "darslik-1.json")) == b'{"jami": 7}'
    assert read(os.path.join(fresh, "data", "0000000001-r0-selfplay.chunk")) == b"o'yin"

def test_restore_never_overwrites_a_newer_local_state_and_keeps_the_log(tmp_path):
    work, backup = str(tmp_path / "ish"), str(tmp_path / "zaxira")
    ckpt(work, b"eski")
    put(os.path.join(work, "t.log"), b"1-qism\n")
    run.sync(work, backup, "t")
    ckpt(work, b"yangi")
    assert not run.restore(work, backup, "t")
    assert read(os.path.join(work, "latest.pt")) == b"yangi"
    fresh = str(tmp_path / "yangi")
    run.restore(fresh, backup, "t")
    assert read(os.path.join(fresh, "t.log")) == b"1-qism\n"

def test_sync_leaves_a_usable_latest_when_the_copy_fails(tmp_path, monkeypatch):
    work, backup = str(tmp_path / "ish"), str(tmp_path / "zaxira")
    ckpt(work, b"birinchi")
    run.sync(work, backup, "t")
    ckpt(work, b"ikkinchi")
    real = run.shutil.copy2
    def broken(src, dst, *a, **kw):
        if dst.endswith("latest.pt.tmp"):
            raise OSError("disk uzildi")
        return real(src, dst, *a, **kw)
    monkeypatch.setattr(run.shutil, "copy2", broken)
    with pytest.raises(OSError, match="disk uzildi"):
        run.sync(work, backup, "t")
    assert read(os.path.join(backup, "latest.pt")) == b"birinchi"

def test_run_resumes_on_a_fresh_machine_from_the_backup(tmp_path):
    def cmd(iters):
        return [sys.executable, "tools/run.py", "t", "--backup", str(tmp_path / "zaxira"),
                "--work", str(tmp_path / "ish"), "--", "--device", "cpu", "--d-model", "32",
                "--n-layers", "1", "--n-heads", "4", "--games-per-iter", "2", "--parallel", "2",
                "--sims", "6", "--sims-final", "6", "--batch-size", "8", "--min-buffer", "8",
                "--iterations", str(iters)]
    first = subprocess.run(cmd(1), cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    assert "yangi yugurish" in first.stdout
    for f in ("latest.pt", "latest.pt.sha256", "final.pt", "t.log"):
        assert os.path.exists(tmp_path / "zaxira" / f), f
    subprocess.run(["rm", "-rf", str(tmp_path / "ish")], check=True)
    again = subprocess.run(cmd(2), cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
    assert "zaxiradan tiklandi" in again.stdout
    assert "Resume" in again.stdout

def test_stop_signal_saves_the_last_state_to_the_backup(tmp_path):
    import time
    import signal
    work, backup = tmp_path / "ish", tmp_path / "zaxira"
    proc = subprocess.Popen([sys.executable, "tools/run.py", "t", "--backup", str(backup), "--work", str(work),
                             "--sync-min", "100", "--", "--device", "cpu", "--d-model", "32", "--n-layers", "1",
                             "--n-heads", "4", "--games-per-iter", "2", "--parallel", "2", "--sims", "6",
                             "--sims-final", "6", "--batch-size", "8", "--min-buffer", "8", "--iterations", "500"],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 600
    while not (work / "latest.pt.sha256").exists() and time.time() < deadline:
        time.sleep(0.5)
    time.sleep(1)
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=300)
    assert proc.returncode == 143, out[-2000:]
    assert "to'xtatish signali" in out
    assert (backup / "latest.pt").exists(), out[-2000:]
