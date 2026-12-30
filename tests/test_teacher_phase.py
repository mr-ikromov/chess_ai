from __future__ import annotations

import os
import re
import sys
import torch
import train
import config
import pytest
import teacher
import schedules
import checkpoint
import subprocess
import numpy as np
from network import ChessNet
import chess_engine_rs as rs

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

def teacher_replay(tmp_path) -> rs.Replay:
    teacher.prepare(SAMPLE, str(tmp_path / "d"), 2000, valid=500)
    r = rs.Replay(1000, teacher=5000)
    r.load(str(tmp_path / "d"))
    return r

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
    valid = rs.Replay(1, teacher=500)
    valid.load(str(tmp_path / "d" / "valid"))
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

def test_train_runs_teacher_then_selfplay_and_resumes(tmp_path):
    ck = tmp_path / "ck"
    n = teacher.prepare(SAMPLE, str(ck / "data"), 1500, valid=300)
    base = [sys.executable, "train.py", "--ckpt-dir", str(ck), "--device", "cpu", "--d-model", "32",
            "--n-layers", "1", "--n-heads", "4", "--batch-size", "32", "--teacher-steps", "3",
            "--games-per-iter", "2", "--parallel", "2", "--sims", "4", "--sims-final", "4",
            "--fast-sims", "2", "--min-buffer", "10",
            "--teacher-frac", "0.5", "--hours", "10", "--iterations", "4", "--log-dir", "none",
            "--no-compile"]
    first = subprocess.run([*base, "--session-hours", "0.0000001"], cwd=ROOT, capture_output=True,
                           text=True, timeout=600)
    assert first.returncode == 0, first.stdout + first.stderr
    out = subprocess.run(base, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Resume:" in out.stdout
    text = first.stdout + out.stdout
    assert re.findall(r"\[USTOZ\] iter=(\d)", text) == ["1", "2"]
    assert re.findall(r"\[METRICS\] iter=(\d)", text) == ["3", "4"]
    assert re.findall(r"ustoz_steps=(\d+)", text) == ["2", "1"]
    assert re.findall(r"ustoz_ulush=([\d.]+)", text) == ["0.50", "0.25"]
    assert "sinov_yurish=" in text
    assert checkpoint.load_ckpt(str(ck / "best.pt"))["meta"]["iter"] == 4
    assert checkpoint.load_ckpt(str(ck / "latest.pt"))["meta"]["iter"] == 4
    assert rs.count_records(str(ck / "data"))["teacher"] == n, "ustoz darslari o'zgardi"
    assert "Stockfish" not in text and "solishtirish:" not in text

def test_train_reads_lessons_from_a_separate_folder_without_copying(tmp_path):
    lessons = tmp_path / "qism_01"
    n = teacher.prepare(SAMPLE, str(lessons), 1500, valid=300)
    before = sorted(os.listdir(lessons))
    ck = tmp_path / "ck"
    cmd = [sys.executable, "train.py", "--ckpt-dir", str(ck), "--teacher-dir", str(lessons),
           "--device", "cpu", "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
           "--batch-size", "32", "--teacher-steps", "3", "--teacher-frac", "1", "--hours", "10",
           "--iterations", "2", "--log-dir", "none", "--no-compile"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert re.search(rf"Pozitsiyalar yuklandi: \w+ {n:,}", out.stdout), out.stdout
    assert re.findall(r"\[USTOZ\] iter=(\d)", out.stdout) == ["1", "2"]
    assert "sinov_yurish=" in out.stdout, "valid/ darslik papkasidan o'qilmadi"
    assert rs.count_records(str(ck / "data"))["teacher"] == 0, "darslar zaxiraga nusxalandi"
    assert sorted(os.listdir(lessons)) == before, "darslik papkasi o'zgardi"

def test_teacher_dir_must_be_a_lesson_part(tmp_path):
    cmd = [sys.executable, "train.py", "--ckpt-dir", str(tmp_path / "ck"),
           "--teacher-dir", str(tmp_path), "--device", "cpu", "--iterations", "1", "--no-compile"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode != 0
    assert "valid topilmadi" in out.stdout + out.stderr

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

def part(tmp_path, name, n, manifest_extra=0):
    d = tmp_path / "CHESS_DATASET" / name
    have = teacher.prepare(SAMPLE, str(d), n, valid=200, chunk=300)
    files = sum(f.endswith(".chunk") for f in os.listdir(d))
    (d / "soni.json").write_text(f'{{"dars": {have}, "fayllar": {files + manifest_extra}}}')
    return have

def plan_cmd(tmp_path, *plan, extra=()):
    return [sys.executable, "train.py", "--ckpt-dir", str(tmp_path / "ck"),
            "--dataset", str(tmp_path / "CHESS_DATASET"), "--teacher-plan", *plan,
            "--device", "cpu", "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
            "--batch-size", "32", "--teacher-steps", "2", "--teacher-frac", "1",
            "--log-dir", "none", "--no-compile", *extra]

def test_teacher_plan_sets_hours_and_paths(tmp_path):
    (tmp_path / "q2" / "valid").mkdir(parents=True)
    args = make_args(dataset=str(tmp_path), teacher_plan=["q2:2", "q3:1.5"])
    config.validate_args(args, is_main=False)
    assert args.hours == 3.5
    assert args.teacher_stages == [(str(tmp_path / "q2"), 2.0), (str(tmp_path / "q3"), 3.5)]
    for bad in (["q2"], ["q2:0"], ["q2:x"], [":2"]):
        with pytest.raises(SystemExit, match="QISM:SOAT"):
            config.validate_args(make_args(dataset=str(tmp_path), teacher_plan=bad), is_main=False)
    with pytest.raises(SystemExit, match="birga berilmaydi"):
        config.validate_args(make_args(teacher_dir=str(tmp_path / "q2"), teacher_plan=["q2:1"]),
                             is_main=False)

@pytest.mark.parametrize(("hours", "want"), [(0.0, 0), (1.99, 0), (2.0, 1), (3.4, 1), (9.0, 1)])
def test_stage_at(hours, want):
    assert schedules.stage_at([2.0, 3.5], hours) == want

def test_lessons_ready_waits_for_every_chunk(tmp_path):
    part(tmp_path, "q", 700)
    d = str(tmp_path / "CHESS_DATASET" / "q")
    assert train.lessons_ready(d, need_count=True)
    (tmp_path / "CHESS_DATASET" / "q" / "soni.json").write_text('{"dars": 1, "fayllar": 99}')
    assert not train.lessons_ready(d, need_count=True)
    os.remove(os.path.join(d, "soni.json"))
    assert not train.lessons_ready(d, need_count=True)
    assert train.lessons_ready(d, need_count=False)

def test_plan_switches_parts_on_time_and_resumes_on_the_right_one(tmp_path):
    n_a, n_b = part(tmp_path, "qism_02", 1500), part(tmp_path, "qism_03", 700)
    cmd = plan_cmd(tmp_path, "qism_02:0.00002", "qism_03:1")
    first = subprocess.run([*cmd, "--iterations", "3"], cwd=ROOT, capture_output=True, text=True,
                           timeout=600)
    assert first.returncode == 0, first.stdout + first.stderr
    assert re.search(rf"Pozitsiyalar yuklandi: \w+ {n_a:,}", first.stdout), first.stdout
    assert f"Darslik almashdi: qism_03, {n_b:,} dars" in first.stdout
    assert rs.count_records(str(tmp_path / "ck" / "data"))["teacher"] == 0
    again = subprocess.run([*cmd, "--iterations", "4"], cwd=ROOT, capture_output=True, text=True,
                           timeout=600)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "Resume:" in again.stdout
    assert re.search(rf"Pozitsiyalar yuklandi: \w+ {n_b:,}", again.stdout), again.stdout
    assert "Darslik almashdi" not in again.stdout

def test_plan_keeps_the_current_part_while_the_next_one_is_still_uploading(tmp_path):
    n_a = part(tmp_path, "qism_02", 1500)
    part(tmp_path, "qism_03", 700, manifest_extra=5)
    out = subprocess.run([*plan_cmd(tmp_path, "qism_02:0.00002", "qism_03:1"), "--iterations", "3"],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("qism_03 hali to'liq emas") == 1
    assert "Darslik almashdi" not in out.stdout
    assert re.search(rf"ustozdan o'rganish, {n_a:,} dars", out.stdout.split("to'liq emas")[-1])
