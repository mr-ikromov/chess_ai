from __future__ import annotations

import os
import sys
import time
import torch
import train
import pytest
import shutil
import hashlib
import schedules
import checkpoint
import contextlib
import subprocess
import numpy as np
import chess_engine_rs as rs
from selfplay import SelfPlay

SCRIPT = os.path.abspath(train.__file__)

def run(ck, *extra, iterations="1"):
    return subprocess.run(
        [sys.executable, SCRIPT, "--device", "cpu", "--precision", "fp32", "--no-compile",
         "--d-model", "32", "--n-layers", "1", "--n-heads", "4", "--iterations", iterations,
         "--games-per-iter", "2", "--parallel", "2", "--sims", "8", "--sims-final", "8",
         "--replay-ratio", "1", "--batch-size", "16", "--min-buffer", "20",          "--ckpt-dir", str(ck), "--log-dir", "none", *extra],
        capture_output=True, text=True, timeout=90)

def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("ck") / "ck"
    r = run(d, iterations="2")
    assert r.returncode == 0, r.stderr[-800:]
    b = torch.load(d / "best.pt", weights_only=True)
    b["meta"]["iter"], b["meta"]["elo"] = 500, 2000.0
    torch.save(b, d / "best.pt")
    (d / "best.pt.sha256").write_text(hashlib.sha256((d / "best.pt").read_bytes()).hexdigest())
    return d

def copy(trained, tmp_path):
    return shutil.copytree(trained, tmp_path / "ck")

def break_file(p, keep_digest):
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) // 2])
    if not keep_digest:
        os.remove(str(p) + ".sha256")

@pytest.mark.parametrize("damage", ["missing", "truncated", "truncated_no_digest"])
def test_best_model_is_never_overwritten_when_latest_is_lost(trained, tmp_path, damage):
    d = copy(trained, tmp_path)
    before = md5(d / "best.pt")
    for name in ("latest.pt", "latest.prev.pt"):
        if not (d / name).exists():
            continue
        if damage == "missing":
            os.remove(d / name)
        else:
            break_file(d / name, keep_digest=damage == "truncated")
    r = run(d, iterations="501")
    assert r.returncode == 0, r.stderr[-800:]
    assert "best.pt" in r.stdout and "iteratsiya 500" in r.stdout, r.stdout[-800:]
    assert md5(d / "best.pt") != before
    assert torch.load(d / "best.pt", weights_only=True)["meta"]["iter"] == 501

def test_previous_checkpoint_is_used_when_latest_is_damaged(trained, tmp_path):
    d = copy(trained, tmp_path)
    assert (d / "latest.prev.pt").exists(), "zaxira nusxa saqlanmagan"
    break_file(d / "latest.pt", keep_digest=True)
    r = run(d, iterations="2")
    assert r.returncode == 0, r.stderr[-800:]
    assert "latest.prev.pt" in r.stdout and "iteratsiya 1" in r.stdout
    assert (d / "latest.pt.buzuq").exists(), "buzuq fayl saqlab qo'yilmadi"

def test_an_untrained_best_model_is_not_used_to_silently_start_over(tmp_path):
    d = tmp_path / "ck"
    untrained = ("--buffer-size", "200000", "--min-buffer", "100000")
    assert run(d, *untrained).returncode == 0
    break_file(d / "latest.pt", keep_digest=True)
    r = run(d, *untrained, iterations="3")
    assert r.returncode != 0 and "TO'XTATILDI" in r.stderr and (d / "latest.pt").exists()

def test_best_model_of_another_architecture_is_reported(trained, tmp_path):
    d = copy(trained, tmp_path)
    big = train.ChessNet(d_model=64, n_layers=2, n_heads=4)
    checkpoint.save_ckpt(str(d / "best.pt"), big, None, {"iter": 5, "elo": 1.0})
    r = run(d, iterations="3")
    assert r.returncode != 0 and "arxitekturasi" in r.stderr and "Traceback" not in r.stderr

def test_nothing_is_started_when_every_checkpoint_is_unreadable(trained, tmp_path):
    d = copy(trained, tmp_path)
    for name in ("latest.pt", "latest.prev.pt", "best.pt"):
        break_file(d / name, keep_digest=True)
    before = {n: md5(d / n) for n in ("latest.pt", "latest.prev.pt", "best.pt")}
    r = run(d, iterations="3")
    assert r.returncode != 0 and "Traceback" not in r.stderr
    assert "TO'XTATILDI" in r.stderr
    assert before == {n: md5(d / n) for n in before}, "buzuq fayllar o'zgartirildi"

def test_dropout_can_change_on_resume(trained, tmp_path):
    r = run(copy(trained, tmp_path), "--dropout", "0.0", iterations="3")
    assert r.returncode == 0, r.stderr[-800:]

def test_resign_threshold_can_always_recover():
    cal = train._ResignCalibrator(start=-0.9, target=0.05, window=10)
    thr = -0.9
    for _ in range(60):
        thr, _ = cal.update(thr, 10, 10)
    assert thr > -1.0, "kalibrlash taslimni butunlay o'chirdi"
    def ev(x):
        return (np.zeros((len(x), rs.action_size()), np.float32),
                np.full(len(x), -1.0, np.float32) * np.where(x[:, -2] >= 0, 1, 1))
    st = SelfPlay(ev, n_parallel=8, sims=2, resign_threshold=thr, resign_playthrough=1.0,
                  seed=1).play_games(8, rs.Replay(10_000), show_progress=False)[1]
    assert st.games == 8
    for _ in range(60):
        thr, _ = cal.update(thr, 10, 0)
    assert thr == pytest.approx(-0.9), "chegara tiklanmadi"

def test_learning_rate_follows_progress_not_a_fixed_iteration_count():
    lr = [schedules.lr_at(10_000, p, 1e-3, 400, 1e-5) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert lr[0] == pytest.approx(1e-3) and lr[-1] == pytest.approx(1e-5)
    assert all(a > b for a, b in zip(lr, lr[1:], strict=False))
    assert schedules.lr_at(0, 0.0, 1e-3, 400, 1e-5) < 1e-5, "isitish ishlamadi"
    assert schedules.lr_at(10_000, 7.0, 1e-3, 400, 1e-5) == pytest.approx(1e-5)

def test_progress_survives_restarts_and_uses_whichever_limit_ends_first():
    assert schedules.progress_at(hours=3.0, total_hours=12.0, it=10, iterations=None) == 0.25
    assert schedules.progress_at(hours=3.0, total_hours=12.0, it=90, iterations=100) == 0.9
    assert schedules.progress_at(hours=30.0, total_hours=12.0, it=0, iterations=None) == 1.0

def test_trained_hours_accumulate_across_sessions(trained, tmp_path):
    d = copy(trained, tmp_path)
    h1 = torch.load(d / "latest.pt", weights_only=True)["meta"]["hours"]
    assert h1 > 0
    assert run(d, iterations="3").returncode == 0
    h2 = torch.load(d / "latest.pt", weights_only=True)["meta"]["hours"]
    assert h2 > h1

def test_session_stops_but_training_does_not_count_as_finished(trained, tmp_path):
    r = run(copy(trained, tmp_path), "--session-hours", "0", iterations="50")
    assert r.returncode == 0 and "sessiya" in r.stdout.lower()

def test_a_damaged_best_model_does_not_stop_training_or_vanish(trained, tmp_path):
    d = copy(trained, tmp_path)
    break_file(d / "best.pt", keep_digest=True)
    broken = md5(d / "best.pt")
    r = run(d, iterations="3")
    assert r.returncode == 0, r.stderr[-800:]
    assert "best.pt o'qilmadi" in r.stdout and md5(d / "best.pt.buzuq") == broken

def _cmd(ck, iterations, launcher=()):
    return [sys.executable, *launcher, SCRIPT, "--device", "cpu", "--precision", "fp32", "--no-compile",
            "--d-model", "32", "--n-layers", "1", "--n-heads", "4", "--iterations", str(iterations),
            "--games-per-iter", "4", "--parallel", "2", "--sims", "8", "--sims-final", "8",
            "--replay-ratio", "1", "--batch-size", "16", "--min-buffer", "20",
            "--ckpt-dir", str(ck), "--log-dir", "none"]

def _on_disk(ck):
    r = rs.Replay(10**6)
    loaded, corrupt, foreign = r.load(str(ck / "data"))
    assert not corrupt and not foreign
    return dict(loaded)["selfplay"]

def test_kill_dash_nine_loses_at_most_one_iteration(tmp_path):
    ck = tmp_path / "ck"
    log = tmp_path / "log"
    with open(log, "w") as f:
        p = subprocess.Popen(_cmd(ck, 500), stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONUNBUFFERED": "1"})
        deadline = time.time() + 80
        while log.read_text().count("[METRICS]") < 4 and time.time() < deadline:
            time.sleep(0.02)
        p.kill()
        p.wait()
    metrics = [ln for ln in log.read_text().splitlines() if ln.startswith("[METRICS]")]
    assert len(metrics) >= 4, log.read_text()[-800:]
    def field(line, name):
        return int(line.split(f" {name}=")[1].split()[0])
    assert _on_disk(ck) >= field(metrics[-2], "buffer"), "bittadan ko'p iteratsiya yo'qoldi"
    done = torch.load(ck / "latest.pt", weights_only=True)["meta"]["iter"]
    assert done >= field(metrics[-1], "iter") - 1
    r = subprocess.run(_cmd(ck, done + 1), capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr[-800:]
    assert "Resume:" in r.stdout and "Pozitsiyalar yuklandi" in r.stdout
    assert f"=== Iteratsiya {done + 1} |" in r.stdout

def test_two_processes_then_one_keep_all_positions(tmp_path):
    ck = tmp_path / "ck"
    two = ("-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2")
    r = subprocess.run(_cmd(ck, 2, two), capture_output=True, text=True, timeout=150,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    names = [f.name for f in (ck / "data").iterdir()]
    assert {n.split("-")[1] for n in names} == {"r0", "r1"}, "bitta jarayon ma'lumotini saqlamadi"
    before = _on_disk(ck)
    r = subprocess.run(_cmd(ck, 3), capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr[-800:]
    assert f"selfplay {before:,}" in r.stdout
    assert _on_disk(ck) > before

@pytest.mark.parametrize("crash_at", range(8))
def test_save_interrupted_at_any_step_leaves_a_readable_latest(tmp_path, monkeypatch, crash_at):
    import train
    from network import ChessNet
    net = ChessNet(d_model=16, n_layers=1, n_heads=2)
    path = str(tmp_path / "latest.pt")
    for it in (1, 2):
        checkpoint.save_ckpt(path, net, None, {"iter": it}, keep_prev=True)
    calls = {"n": 0}
    real = {name: getattr(train.os, name) for name in ("replace", "remove", "link")}
    def counted(name):
        def f(*a, **k):
            calls["n"] += 1
            if calls["n"] > crash_at:
                raise KeyboardInterrupt("uzildi")
            return real[name](*a, **k)
        return f
    for name in real:
        monkeypatch.setattr(train.os, name, counted(name))
    with contextlib.suppress(KeyboardInterrupt):
        checkpoint.save_ckpt(path, net, None, {"iter": 3}, keep_prev=True)
    monkeypatch.undo()
    ck, used = checkpoint.find_resume(str(tmp_path), quarantine=False)
    assert used == path and ck["meta"]["iter"] in (2, 3)
    assert not list(tmp_path.glob("*.buzuq"))
