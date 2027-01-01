from __future__ import annotations

import os
import re
import sys
import json
import torch
import train
import config
import pytest
import lessons
import teacher
import schedules
import checkpoint
import subprocess
import numpy as np
from network import ChessNet
import chess_engine_rs as rs
from records import load_lessons

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "tests", "data", "lichess_sample.jsonl.zst")

@pytest.mark.parametrize(("progress", "frac", "mix", "want"), [
    (0.0, 0.25, 0.5, 1.0), (0.24, 0.25, 0.5, 1.0), (0.25, 0.25, 0.5, 0.5),
    (0.625, 0.25, 0.5, 0.25), (1.0, 0.25, 0.5, 0.0), (0.5, 0.0, 0.3, 0.15),
    (0.5, 0.25, 0.0, 0.0), (0.99, 1.0, 0.5, 1.0),
])
def test_teacher_share_follows_the_schedule(progress, frac, mix, want):
    assert schedules.teacher_share_at(progress, frac, mix) == pytest.approx(want)

@pytest.mark.parametrize(("total", "want"), [
    (10_000, 128_592), (250_000, 250_000), (1_000_000, 493_790), (100_000_000, 4_000_000),
])
def test_selfplay_window_grows_slower_than_the_data(total, want):
    assert schedules.selfplay_window(total, 4_000_000, 40_000) == pytest.approx(want, rel=1e-3)

def test_default_run_learns_only_from_the_teacher():
    assert make_args().teacher_frac == 1.0

def lesson_dir(tmp_path, positions: int = 2000, valid: int = 500) -> str:
    out = str(tmp_path / "d")
    teacher.prepare(SAMPLE, out, positions, valid=valid, rows=1000)
    return out

def teacher_replay(tmp_path) -> rs.Replay:
    return load_lessons(rs.Replay(1000, teacher=5000), os.path.join(lesson_dir(tmp_path), "data", "train"))

def make_args(**kw):
    args = config.build_parser().parse_args([])
    for k, v in {"batch_size": 64, "precision": "fp32", "warmup_steps": 0, **kw}.items():
        setattr(args, k, v)
    return args

def test_batch_counts(tmp_path):
    r = teacher_replay(tmp_path)
    args = make_args(batch_size=100)
    none = {"tablebase": 0, "av": 0}
    assert train.batch_counts(args, r, 1.0) == {"selfplay": 0, "teacher": 100, **none}
    assert train.batch_counts(args, r, 0.5) == {"selfplay": 50, "teacher": 50, **none}
    empty = rs.Replay(10, teacher=10)
    assert train.batch_counts(args, empty, 0.5)["teacher"] == 0

def test_value_target_of_teacher_rows_ignores_the_outcome(monkeypatch, tmp_path):
    seen = []
    real = train._wdl_soft_target
    monkeypatch.setattr(train, "_wdl_soft_target",
                        lambda z, q, b, s: seen.append(b.clone()) or real(z, q, b, s))
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    train.train_phase(net, net, opt, torch.amp.GradScaler("cuda", enabled=False),
                      teacher_replay(tmp_path), make_args(), np.random.default_rng(0), None, 0, 0.0,
                      "cpu", None, None, steps=2, value_blend=0.7, teacher_share=1.0)
    assert len(seen) == 2 and all((b == 0).all() for b in seen)

def test_validate_sees_learning(tmp_path):
    r = teacher_replay(tmp_path)
    valid = lessons.validation(str(tmp_path / "d"))
    torch.manual_seed(0)
    net = ChessNet(d_model=64, n_layers=2, n_heads=4)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    def check(data):
        return train.validate(net, data, "cpu", False, torch.float32, batches=1)
    before, before_seen = check(valid), check(r)
    train.train_phase(net, net, opt, torch.amp.GradScaler("cuda", enabled=False), r,
                      make_args(lr=1e-3), np.random.default_rng(0), None, 0, 0.0, "cpu", None, None,
                      steps=200, teacher_share=1.0)
    assert check(valid)["wdl"] < 0.95 * before["wdl"]
    assert check(r)["policy"] < 0.97 * before_seen["policy"]
    assert net.training

def progress(ck) -> dict:
    with open(ck / "darslik-0.json", encoding="utf-8") as f:
        return json.load(f)

def test_train_runs_teacher_then_selfplay_and_resumes(tmp_path):
    ck = tmp_path / "ck"
    folder = lesson_dir(tmp_path, 1500, 300)
    base = [sys.executable, "train.py", "--ckpt-dir", str(ck), "--device", "cpu", "--d-model", "32",
            "--n-layers", "1", "--n-heads", "4", "--batch-size", "32", "--teacher-steps", "3",
            "--games-per-iter", "2", "--parallel", "2", "--sims", "4", "--sims-final", "4",
            "--fast-sims", "2", "--min-buffer", "10", "--lessons", folder, "--teacher-positions", "400",
            "--teacher-frac", "0.5", "--hours", "10", "--iterations", "4", "--log-dir", "none",
            "--no-compile"]
    first = subprocess.run([*base, "--session-hours", "0.0000001"], cwd=ROOT, capture_output=True,
                           text=True, timeout=600)
    assert first.returncode == 0, first.stdout + first.stderr
    assert progress(ck)["jami"] == 400 + 3 * 32
    out = subprocess.run(base, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Resume:" in out.stdout
    text = first.stdout + out.stdout
    assert re.findall(r"\[USTOZ\] iter=(\d)", text) == ["1", "2"]
    assert re.findall(r"\[METRICS\] iter=(\d)", text) == ["3", "4"]
    assert re.findall(r"ustoz_steps=(\d+)", text) == ["2", "1"]
    assert re.findall(r"ustoz_ulush=([\d.]+)", text) == ["0.50", "0.25"]
    assert "sinov_yurish=" in text
    assert progress(ck)["jami"] > 2 * 400 + 3 * 32 * 2
    assert checkpoint.load_ckpt(str(ck / "best.pt"))["meta"]["iter"] == 4
    assert checkpoint.load_ckpt(str(ck / "latest.pt"))["meta"]["iter"] == 4
    assert rs.count_records(str(ck / "data"))["teacher"] == 0, "ustoz darslari zaxiraga yozildi"
    assert "Stockfish" not in text and "solishtirish:" not in text

def test_teacher_run_reads_the_stream_and_leaves_the_folder_alone(tmp_path):
    folder = lesson_dir(tmp_path, 1500, 300)
    before = {f: os.path.getmtime(os.path.join(folder, "data", "train", f)) for f in os.listdir(os.path.join(folder, "data", "train"))}
    ck = tmp_path / "ck"
    cmd = [sys.executable, "train.py", "--ckpt-dir", str(ck), "--lessons", folder, "--teacher-positions", "500",
           "--device", "cpu", "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
           "--batch-size", "32", "--teacher-steps", "3", "--teacher-frac", "1", "--hours", "10",
           "--log-dir", "none", "--no-compile"]
    out = subprocess.run([*cmd, "--iterations", "1"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Darsliklar:" in out.stdout and "bufer 500 dars" in out.stdout, out.stdout
    assert re.findall(r"\[USTOZ\] iter=(\d)", out.stdout) == ["1"]
    assert "sinov_yurish=" in out.stdout, "validation o'qilmadi"
    assert progress(ck)["jami"] == 500 + 3 * 32
    again = subprocess.run([*cmd, "--iterations", "2"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert again.returncode == 0, again.stdout + again.stderr
    assert progress(ck)["jami"] == 2 * (500 + 3 * 32)
    assert rs.count_records(str(ck / "data"))["teacher"] == 0, "darslar zaxiraga nusxalandi"
    assert {f: os.path.getmtime(os.path.join(folder, "data", "train", f)) for f in before} == before

def test_lessons_must_be_a_folder_or_a_dataset(tmp_path):
    for source, message in ((str(tmp_path / "yoq"), "darslik papkasi ham"), (str(tmp_path), "darslik fayli qolmadi")):
        cmd = [sys.executable, "train.py", "--ckpt-dir", str(tmp_path / "ck"), "--lessons", source,
               "--device", "cpu", "--iterations", "1", "--no-compile"]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert out.returncode != 0
        assert message in out.stdout + out.stderr

def test_init_starts_a_fresh_run_from_given_weights(tmp_path):
    src = ChessNet(d_model=32, n_layers=1, n_heads=4)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(0.1)
    init = str(tmp_path / "init.pt")
    checkpoint.save_ckpt(init, src, None, {"iter": 7})
    ck = tmp_path / "ck"
    def run(iterations):
        cmd = [sys.executable, "train.py", "--ckpt-dir", str(ck), "--device", "cpu",
               "--d-model", "64", "--n-layers", "2", "--n-heads", "4", "--batch-size", "32",
               "--games-per-iter", "1", "--parallel", "1", "--sims", "4", "--sims-final", "4",
               "--min-buffer", "10000",
               "--iterations", str(iterations), "--log-dir", "none", "--no-compile", "--init", init]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert out.returncode == 0, out.stdout + out.stderr
        return out.stdout
    assert "Boshlang'ich og'irliklar" in run(1)
    best = checkpoint.load_ckpt(str(ck / "best.pt"))
    assert best["hparams"]["d_model"] == 32
    for k, v in src.state_dict().items():
        assert torch.equal(best["model"][k], v), k
    assert "--init e'tiborga olinmadi" in run(2)

@pytest.mark.parametrize("start,final,progress,want", [
    (1.0, None, 0.7, 1.0), (1.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.25, 0.75),
    (1.0, 0.3, 1.0, 0.3), (1.0, 0.0, 1.5, 0.0),
])
def test_endgame_temperature_schedule(start, final, progress, want):
    assert schedules.temp_endgame_at(start, final, progress) == pytest.approx(want)
