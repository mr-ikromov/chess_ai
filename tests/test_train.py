from __future__ import annotations

import os
import sys
import math
import torch
import train
import config
import pytest
import weakref
import argparse
import schedules
import checkpoint
import subprocess
import numpy as np
import chess_engine_rs as rs
from records import play, records
from network import INPUT_SIZE, ChessNet

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

A = rs.action_size()

def mock_eval(x):
    return np.zeros((x.shape[0], A), dtype=np.float32), np.zeros(x.shape[0], dtype=np.float32)

def test_ema_tracks_weights():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    ema = train.EMA(net, decay=0.5)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    ema.update(net)
    shadow = ema.shadow["square_proj.weight"]
    live = net.state_dict()["square_proj.weight"]
    assert not torch.allclose(shadow, live)
    assert torch.allclose(shadow, live - 0.5, atol=1e-5)
    target = ChessNet(d_model=32, n_layers=1, n_heads=4)
    ema.copy_to(target)
    assert torch.allclose(target.state_dict()["square_proj.weight"], shadow)

def test_ema_state_roundtrip():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    ema = train.EMA(net, decay=0.9)
    st = ema.state()
    ema2 = train.EMA(ChessNet(d_model=32, n_layers=1, n_heads=4), decay=0.9)
    ema2.load(st)
    for k in ema.shadow:
        assert torch.allclose(ema.shadow[k], ema2.shadow[k])

def test_param_groups_exclude_norms_and_biases_from_decay():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    groups = train.param_groups(net, weight_decay=0.1)
    assert len(groups) == 2
    decay, no_decay = groups
    assert decay["weight_decay"] == 0.1
    assert no_decay["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in decay["params"]), "decay guruhida 1D parametr bor"
    assert all(p.ndim <= 1 for p in no_decay["params"]), "no-decay guruhida matritsa bor"
    total = len(decay["params"]) + len(no_decay["params"])
    assert total == len([p for p in net.parameters() if p.requires_grad])

def test_checkpoint_roundtrip_preserves_model_and_ema(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    ema = train.EMA(net, decay=0.99)
    path = str(tmp_path / "ck.pt")
    checkpoint.save_ckpt(path, net, opt, {"iter": 7, "elo": 1234.0}, ema)
    assert os.path.exists(path)
    assert not os.path.exists(path + ".tmp"), "vaqtinchalik fayl qolib ketdi"
    ck = checkpoint.load_ckpt(path)
    assert ck["meta"]["iter"] == 7 and ck["meta"]["elo"] == 1234.0
    assert ck["hparams"] == net.hparams
    assert "model_card" in ck["meta"] and ck["meta"]["model_card"]["n_params"] > 0
    restored = ChessNet(**ck["hparams"])
    restored.load_state_dict(ck["model"])
    x = torch.randn(2, rs.input_size())
    net.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(net(x)[0], restored(x)[0], atol=1e-6)

def _args(**kw):
    base = vars(config.build_parser().parse_args([]))
    small = {
        "sims": 4, "sims_final": 4, "parallel": 2, "leaves_per_wave": 2, "games_per_iter": 2,
        "buffer_size": 100, "batch_size": 8, "iterations": 1, "min_buffer": 8,
        "warmup_steps": 0, "temp_moves": 2, "d_model": 64,
        "n_layers": 2, "n_heads": 4, "device": "cpu",
    }
    assert set(small) | set(kw) <= set(base), f"parserda yo'q: {(set(small) | set(kw)) - set(base)}"
    return argparse.Namespace(**{**base, **small, **kw})

@pytest.mark.parametrize("bad", [
    {"sims": 0}, {"parallel": -1}, {"buffer_size": 0}, {"batch_size": 0},
    {"games_per_iter": 0},
    {"leaves_per_wave": 0}, {"iterations": 0}, {"replay_ratio": 0.0}, {"data_disk_gb": 0.0},
    {"min_buffer": 101},
    {"resign_playthrough": 1.5}, {"resign_threshold": -2.0}, {"fpu": -1.0},
    {"batch_size": 1000, "buffer_size": 100},
])
def test_validate_rejects_bad_arguments(bad):
    with pytest.raises(SystemExit):
        config.validate_args(_args(**bad), is_main=True)

def test_model_size_and_precision_come_from_command_line():
    a = config.build_parser().parse_args(["--n-layers", "9", "--d-model", "320", "--n-heads", "5", "--precision", "bf16"])
    assert (a.n_layers, a.d_model, a.n_heads, a.precision) == (9, 320, 5, "bf16")
    with pytest.raises(SystemExit):
        config.build_parser().parse_args(["--preset", "noutbuk"])

@pytest.mark.parametrize("precision", ["auto", "fp32", "fp16", "bf16"])
def test_resolve_precision_on_cpu_is_fp32(precision):
    assert config.resolve_precision(precision, "cpu") == (False, torch.float32)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kerak")
def test_resolve_precision_on_gpu():
    assert config.resolve_precision("fp32", "cuda") == (False, torch.float32)
    assert config.resolve_precision("fp16", "cuda") == (True, torch.float16)
    assert config.resolve_precision("bf16", "cuda") == (True, torch.bfloat16)
    want = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    assert config.resolve_precision("auto", "cuda") == (True, want)

def test_validate_accepts_sane_arguments():
    a = _args()
    config.validate_args(a, is_main=True)
    assert a.sims_final >= a.sims

def test_validate_raises_min_buffer_to_batch_size():
    a = _args(min_buffer=1, batch_size=8)
    config.validate_args(a, is_main=True)
    assert a.min_buffer == 8

def test_load_ckpt_reports_missing_file_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        checkpoint.load_ckpt(str(tmp_path / "yoq.pt"))

def _tiny_train_args(**kw):
    base = {
        "train_steps": 4, "batch_size": 4, "accum_steps": 1, "lr": 1e-3, "lr_min": 1e-5,
        "warmup_steps": 0, "grad_clip": 1.0, "policy_weight": 1.0, "value_weight": 1.0,
        "label_smoothing": 0.0, "precision": "fp32",
        "value_blend": 0.7, "wdl_smoothing": 0.02, "mlh_weight": 0.1,
        "tb_distill_frac": 0.0, "tb_distill_pool": 0,
    }
    base.update(kw)
    return argparse.Namespace(**base)

def _tiny_buffer():
    from selfplay import SelfPlay
    buf = rs.Replay(1000, tablebase=1000)
    SelfPlay(mock_eval, n_parallel=2, sims=4, seed=1,
             opening_random_plies=2).play_games(2, buf, show_progress=False)
    return buf

def test_train_phase_skips_nonfinite_loss(capsys):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    with torch.no_grad():
        next(iter(net.parameters())).mul_(float("inf"))
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=4)
    with pytest.raises(RuntimeError, match="beqaror|buzilgan"):
        train.train_phase(net, net, opt, scaler, _tiny_buffer(), args,
                          np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps)
    out = capsys.readouterr().out
    assert "chekli emas" in out

def test_train_phase_aborts_on_long_nonfinite_run():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    with torch.no_grad():
        next(iter(net.parameters())).mul_(float("inf"))
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=40)
    with pytest.raises(RuntimeError):
        train.train_phase(net, net, opt, scaler, _tiny_buffer(), args,
                          np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps)

def test_train_phase_runs_normally_on_healthy_model():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=4)
    ploss, wloss, macc, wacc, mloss, step = train.train_phase(
        net, net, opt, scaler, _tiny_buffer(), args,
        np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps,
    )
    assert step == 4
    assert math.isfinite(ploss) and math.isfinite(wloss) and math.isfinite(mloss)
    assert mloss >= 0.0, f"MLH loss manfiy: {mloss}"
    assert 0.0 <= macc <= 1.0 and 0.0 <= wacc <= 1.0
    assert all(torch.isfinite(p).all() for p in net.parameters())

def test_export_onnx_keeps_unrelated_files(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from network import export_onnx
    keep = tmp_path / "best.onnx.backup"
    keep.write_text("muhim")
    other = tmp_path / "boshqa.txt"
    other.write_text("tegmang")
    export_onnx(ChessNet(d_model=32, n_layers=1, n_heads=4), str(tmp_path / "best.onnx"))
    assert keep.exists(), "begona fayl o'chirildi"
    assert other.exists()
    assert (tmp_path / "best.onnx").exists()

def test_export_onnx_overwrites_its_own_output(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from network import export_onnx
    path = str(tmp_path / "best.onnx")
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    export_onnx(net, path)
    first = os.path.getsize(path)
    export_onnx(net, path)
    assert os.path.getsize(path) == first

def test_logger_writes_scalars_when_tensorboard_available(tmp_path):
    pytest.importorskip("torch.utils.tensorboard")
    d = tmp_path / "logs"
    lg = train.Logger(str(d))
    lg.scalar("loss/policy", 1.23, 1)
    lg.scalar("loss/policy", 1.10, 2)
    lg.close()
    assert d.exists()
    assert list(d.iterdir()), "TensorBoard fayli yozilmadi"

def test_logger_is_noop_without_directory():
    lg = train.Logger(None)
    assert lg.writer is None
    lg.scalar("x", 1.0, 1)
    lg.close()

def test_logger_survives_broken_directory(tmp_path, capsys):
    blocker = tmp_path / "fayl"
    blocker.write_text("men papka emasman")
    lg = train.Logger(str(blocker / "logs"))
    assert lg.writer is None
    lg.scalar("x", 1.0, 1)
    lg.close()
    assert "TensorBoard yo'q" in capsys.readouterr().out

def test_maybe_compile_disabled_returns_same_object():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    assert train.maybe_compile(net, False) is net

def test_maybe_compile_falls_back_on_error(monkeypatch, capsys):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    def boom(*a, **k):
        raise RuntimeError("compile yo'q")
    monkeypatch.setattr(torch, "compile", boom)
    out = train.maybe_compile(net, True)
    assert out is net
    assert "ishlamadi" in capsys.readouterr().out

def test_maybe_compile_returns_compiled_object(monkeypatch, capsys):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    sentinel = object()
    monkeypatch.setattr(torch, "compile", lambda m: sentinel)
    assert train.maybe_compile(net, True) is sentinel
    assert "yoqildi" in capsys.readouterr().out

def test_ema_copies_non_float_buffers_verbatim():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    net.register_buffer("counter", torch.tensor([5], dtype=torch.long))
    ema = train.EMA(net, decay=0.5)
    net.counter.fill_(9)
    ema.update(net)
    assert ema.shadow["counter"].item() == 9, "butun-son buferi ko'chirilmadi"

def test_low_disk_warning_is_printed(monkeypatch, capsys, tmp_path):
    import shutil as _shutil
    from collections import namedtuple
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(_shutil, "disk_usage", lambda p: Usage(1, 1, 1_000_000))
    checkpoint.warn_low_disk(str(tmp_path / "x.pt"), min_mb=500)
    assert "disk kam" in capsys.readouterr().out

def test_low_disk_check_never_raises(monkeypatch, tmp_path):
    import shutil as _shutil
    def boom(p):
        raise OSError("disk yo'q")
    monkeypatch.setattr(_shutil, "disk_usage", boom)
    checkpoint.warn_low_disk(str(tmp_path / "x.pt"), min_mb=500)

def test_validate_warns_on_excessive_leaves_per_wave(capsys):
    config.validate_args(_args(leaves_per_wave=128), is_main=True)
    assert "leaves-per-wave" in capsys.readouterr().out

def test_validate_accepts_auto_parallel():
    config.validate_args(_args(parallel=0), is_main=True)

def test_validate_raises_sims_final_to_sims(capsys):
    a = _args(sims=20, sims_final=5)
    config.validate_args(a, is_main=True)
    assert a.sims_final == 20
    assert "sims-final" in capsys.readouterr().out

def test_validate_is_quiet_for_non_main_rank(capsys):
    config.validate_args(_args(leaves_per_wave=128), is_main=False)
    assert capsys.readouterr().out == ""

def test_param_groups_skips_frozen_parameters():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    frozen = 0
    for name, p in net.named_parameters():
        if "square_proj" in name:
            p.requires_grad_(False)
            frozen += 1
    assert frozen > 0
    groups = train.param_groups(net, 1e-4)
    total = sum(len(g["params"]) for g in groups)
    trainable = sum(1 for p in net.parameters() if p.requires_grad)
    assert total == trainable, "muzlatilgan parametr guruhga qo'shildi"
    for g in groups:
        for p in g["params"]:
            assert p.requires_grad

def test_validate_rejects_out_of_range_resign_playthrough_once():
    with pytest.raises(SystemExit, match="resign-playthrough"):
        config.validate_args(_args(resign_playthrough=1.5), is_main=True)
    with pytest.raises(SystemExit, match="resign-playthrough"):
        config.validate_args(_args(resign_playthrough=-0.2), is_main=False)
    sources = [os.path.join(ROOT_DIR, f) for f in ("train.py", "config.py")]
    found = 0
    for f in sources:
        with open(f, encoding="utf-8") as fh:
            found += fh.read().count("--resign-playthrough 0..1")
    assert found == 1, "tekshiruv takrorlangan"

def test_load_ckpt_refuses_legacy_pickle_without_flag(tmp_path, monkeypatch):
    import argparse as _argparse
    p = tmp_path / "legacy.pt"
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    torch.save({"model": net.state_dict(), "hparams": net.hparams,
                "args": _argparse.Namespace(lr=0.01)}, p)
    monkeypatch.setattr(checkpoint, "ALLOW_UNSAFE", False)
    with pytest.raises(RuntimeError, match="allow-unsafe-ckpt"):
        checkpoint.load_ckpt(str(p))
    monkeypatch.setattr(checkpoint, "ALLOW_UNSAFE", True)
    ck = checkpoint.load_ckpt(str(p))
    assert ck["args"].lr == 0.01

def test_train_phase_aborts_when_weights_become_nonfinite(monkeypatch):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=4)
    real_step = opt.step
    def poison():
        real_step()
        with torch.no_grad():
            next(iter(net.parameters())).fill_(float("nan"))
    monkeypatch.setattr(opt, "step", poison)
    with pytest.raises(RuntimeError, match="NaN/Inf|beqaror|buzilgan"):
        train.train_phase(net, net, opt, scaler, _tiny_buffer(), args,
                          np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps)

class _InfUnderAutocast(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x, with_av=False):
        out = self.inner(x, with_av=with_av)
        if torch.is_autocast_enabled("cuda"):
            return (out[0] * float("inf"), *out[1:])
        return out

@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 autocast faqat CUDA da")
def test_train_phase_retries_fp16_overflow_in_fp32(capsys):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4).cuda()
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    args = _tiny_train_args(train_steps=20, precision="fp16")
    ploss, wloss, macc, wacc, mloss, step = train.train_phase(
        _InfUnderAutocast(net), net, opt, scaler, _tiny_buffer(), args,
        np.random.default_rng(0), None, 0, 0.0, "cuda", None, None, steps=args.train_steps,
    )
    assert step == 20
    assert math.isfinite(ploss) and math.isfinite(wloss) and math.isfinite(mloss)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert "fp32 da qayta hisoblandi" in capsys.readouterr().out

class _NanOnceThenWatch(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0
        self.nan_ref = None
        self.alive = []

    def forward(self, x, with_av=False):
        self.calls += 1
        if self.nan_ref is not None:
            self.alive.append(self.nan_ref() is not None)
            self.nan_ref = None
        out = self.inner(x, with_av=with_av)
        if self.calls == 2:
            bad = out[0] * float("nan")
            self.nan_ref = weakref.ref(bad)
            return (bad, *out[1:])
        return out

def test_train_phase_frees_graph_of_skipped_nonfinite_step():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=4)
    model = _NanOnceThenWatch(net)
    *_, step = train.train_phase(model, net, opt, scaler, _tiny_buffer(), args,
                                 np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps)
    assert step == 3
    assert model.alive == [False]

class _AlwaysOOM(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        raise torch.OutOfMemoryError("sun'iy OOM")

def test_train_phase_aborts_on_persistent_oom():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=30)
    wrapped = _AlwaysOOM(net)
    with pytest.raises(RuntimeError, match="OOM berdi"):
        train.train_phase(wrapped, net, opt, scaler, _tiny_buffer(), args,
                          np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps)
    assert wrapped.calls > 10, "OOM chegarasidan oldin to'xtab qoldi"

def test_train_phase_tolerates_a_few_ooms(capsys):
    class _FlakyOOM(torch.nn.Module):
        def __init__(self, inner, fail_first):
            super().__init__()
            self.inner = inner
            self.fail_first = fail_first
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            if self.calls <= self.fail_first:
                raise torch.OutOfMemoryError("sun'iy OOM")
            return self.inner(x)
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(train_steps=12)
    wrapped = _FlakyOOM(net, 3)
    out = train.train_phase(wrapped, net, opt, scaler, _tiny_buffer(), args,
                            np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=args.train_steps)
    assert out[0] > 0.0, "OOM'dan keyin trening davom etmadi"
    assert "OOM" in capsys.readouterr().out

class _FakeScaler:
    def __init__(self, enabled, state):
        self._enabled = enabled
        self._state = state

    def is_enabled(self):
        return self._enabled

    def state_dict(self):
        return self._state

def test_save_ckpt_round_trips_scaler_state(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    state = {"scale": 1024.0, "growth_tracker": 3}
    p = str(tmp_path / "c.pt")
    checkpoint.save_ckpt(p, net, opt, {"iter": 1}, None, _FakeScaler(True, state))
    blob = checkpoint.load_ckpt(p)
    assert blob.get("scaler") == state, "GradScaler holati saqlanmadi"

def test_save_ckpt_omits_disabled_scaler(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    p = str(tmp_path / "c.pt")
    checkpoint.save_ckpt(p, net, None, {"iter": 1}, None, _FakeScaler(False, {"scale": 1.0}))
    assert "scaler" not in checkpoint.load_ckpt(p)
    checkpoint.save_ckpt(p, net, None, {"iter": 1}, None, None)
    assert "scaler" not in checkpoint.load_ckpt(p)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kerak")
def test_real_gradscaler_state_round_trips(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4).cuda()
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    opt = torch.optim.SGD(net.parameters(), lr=0.0)
    logits, wdl, _ = net(torch.randn(4, INPUT_SIZE, device="cuda"))
    scaler.scale(logits.float().mean() + wdl.float().mean()).backward()
    scaler.step(opt)
    scaler.update(1024.0)
    p = str(tmp_path / "c.pt")
    checkpoint.save_ckpt(p, net, None, {"iter": 1}, None, scaler)
    fresh = torch.amp.GradScaler("cuda", enabled=True)
    assert fresh.get_scale() != scaler.get_scale()
    fresh.load_state_dict(checkpoint.load_ckpt(p)["scaler"])
    assert fresh.get_scale() == scaler.get_scale()

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU kerak")
def test_autotune_batch_steps_down_and_restores_weights():
    net = ChessNet(d_model=64, n_layers=2, n_heads=4).cuda()
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    chosen = train.autotune_batch(net, "cuda", 131072, True, torch.float16, 1e-3, 0.01)
    assert 16 <= chosen < 131072, f"OOM'dan pasaymadi: {chosen}"
    after = net.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before), "og'irliklar tiklanmadi"
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU kerak")
def test_autotune_batch_keeps_fitting_size():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4).cuda()
    assert train.autotune_batch(net, "cuda", 32, True, torch.float16, 1e-3, 0.01) == 32

def test_resume_end_to_end(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ck = str(tmp_path / "ck")
    base = [sys.executable, os.path.join(root, "train.py"), "--device", "cpu",
            "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
            "--games-per-iter", "2", "--parallel", "2", "--sims", "6",
            "--min-buffer", "40", "--replay-ratio", "1", "--batch-size", "8",
                        "--ckpt-dir", ck, "--log-dir", "none"]
    first = subprocess.run([*base, "--iterations", "1"], cwd=root,
                           capture_output=True, text=True, timeout=900)
    assert first.returncode == 0, first.stdout[-600:]
    best = torch.load(os.path.join(ck, "best.pt"), weights_only=True)
    assert best["meta"]["iter"] == 1, "o'qimagan model best.pt bo'lib qoldi"
    second = subprocess.run([*base, "--iterations", "2"], cwd=root,
                            capture_output=True, text=True, timeout=900)
    assert second.returncode == 0, second.stdout[-600:]
    out2 = second.stdout
    assert "Resume:" in out2, f"resume bo'lmadi:\n{out2[:600]}"
    assert "Pozitsiyalar yuklandi" in out2, f"buffer tiklanmadi:\n{out2[:600]}"
    assert "=== Iteratsiya 2 |" in out2, f"iteratsiya davom etmadi:\n{out2[-600:]}"

def test_parallel_warning_is_gpu_aware(capsys):
    config.validate_args(_args(parallel=2, leaves_per_wave=8, device="cuda"), is_main=True)
    assert "GPU to'liq yuklanmaydi" in capsys.readouterr().out
    for kw in ({"parallel": 0}, {"parallel": 64, "leaves_per_wave": 8},
               {"parallel": 2, "device": "cpu"}):
        config.validate_args(_args(**{"device": "cuda", **kw}), is_main=True)
        assert "GPU to'liq" not in capsys.readouterr().out, kw

def test_resign_threshold_auto_calibration_simulates_user_run():
    thr, target, log = -0.9, 0.05, []
    for fp in [float("nan"), float("nan"), 0.25, 0.40, 0.25, 0.0, 0.0, 0.10, 0.0]:
        prev = thr
        if fp == fp and fp > target and thr > -1.0:
            thr = max(-1.0, round(thr - 0.02, 4))
        log.append((fp, prev, thr))
    assert thr < -0.9, "fp 25-40% bo'lsa ham chegara qattiqlashmadi"
    assert thr == -0.98, f"kutilgan -0.98, olingan {thr}"
    assert all(a >= b for _, a, b in log), "chegara yumshab ketdi"

def test_validate_rejects_bad_resign_fp_target():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(SystemExit, match="resign-fp-target"):
            config.validate_args(_args(resign_fp_target=bad), is_main=True)
    config.validate_args(_args(resign_fp_target=0.05), is_main=True)

def test_resign_threshold_survives_resume(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    p = str(tmp_path / "latest.pt")
    checkpoint.save_ckpt(p, net, None, {"iter": 5, "elo": 1000.0, "resign_threshold": -0.98}, None, None)
    meta = checkpoint.load_ckpt(p)["meta"]
    assert meta["resign_threshold"] == -0.98, "kalibrlangan chegara saqlanmadi"

def test_ema_horizon_follows_the_length_of_training():
    class One(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    for total in (500, 20_000):
        net = One()
        ema = train.EMA(net)
        for step in range(total):
            net.w.data.fill_(1.0 if step >= total * 0.98 else 0.0)
            ema.update(net, step)
        assert ema.shadow["w"].item() == pytest.approx(0.5, abs=0.03), total

def test_ema_decay_explicit_value_is_respected():
    a = _args(ema_decay=0.9)
    config.validate_args(a, is_main=False)
    assert a.ema_decay == 0.9
    a0 = _args(ema_decay=0.0)
    config.validate_args(a0, is_main=False)
    assert a0.ema_decay == 0.0
    with pytest.raises(SystemExit, match="ema-decay"):
        config.validate_args(_args(ema_decay=1.5), is_main=False)

def test_wdl_soft_target_blends_outcome_and_search():
    z = torch.tensor([0, 1, 2])
    q = torch.tensor([1.0, 0.0, -1.0])
    t1 = train._wdl_soft_target(z, q, blend=1.0, smoothing=0.0)
    assert torch.allclose(t1, torch.eye(3))
    t0 = train._wdl_soft_target(z, q, blend=0.0, smoothing=0.0)
    assert torch.allclose(t0, torch.eye(3), atol=1e-6)
    t = train._wdl_soft_target(
        torch.tensor([0]), torch.tensor([-1.0]), blend=0.5, smoothing=0.0
    )
    assert abs(t[0, 0].item() - 0.5) < 1e-6
    assert abs(t[0, 2].item() - 0.5) < 1e-6
    for b in (0.0, 0.3, 1.0):
        for sm in (0.0, 0.05):
            tt = train._wdl_soft_target(z, q, blend=b, smoothing=sm)
            assert torch.allclose(tt.sum(dim=1), torch.ones(3), atol=1e-5)
            assert (tt >= 0).all()

def test_wdl_soft_target_handles_intermediate_q():
    t = train._wdl_soft_target(
        torch.tensor([1]), torch.tensor([0.4]), blend=0.0, smoothing=0.0
    )
    assert abs(t[0, 0].item() - 0.4) < 1e-6
    assert abs(t[0, 1].item() - 0.6) < 1e-6
    assert abs(t[0, 2].item() - 0.0) < 1e-6

def test_mlh_head_outputs_valid_range_and_learns():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    x = torch.randn(6, INPUT_SIZE)
    _, _, mlh = net(x)
    assert mlh.shape == (6,)
    assert (mlh >= 0).all() and (mlh <= 1).all(), "MLH [0,1] oralig'idan chiqdi"
    target = torch.full((6,), 0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    first = last = None
    for i in range(40):
        opt.zero_grad()
        _, _, m = net(x)
        loss = torch.nn.functional.smooth_l1_loss(m, target)
        loss.backward()
        opt.step()
        if i == 0:
            first = loss.item()
        last = loss.item()
    assert last < first, f"MLH o'rganmadi: {first:.4f} -> {last:.4f}"

def test_train_phase_uses_tablebase_distillation():
    buf = _tiny_buffer()
    buf.push_tablebase(rs.Tablebase.generate_3piece(), 500, 3, 3)
    seen = []
    class Spy:
        size = buf.size
        def batch(self, seed, **kw):
            seen.append((kw["selfplay"], kw["tablebase"]))
            return buf.batch(seed, **kw)
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    args = _tiny_train_args(batch_size=8, tb_distill_frac=0.5)
    out = train.train_phase(net, net, opt, scaler, Spy(), args,
                            np.random.default_rng(0), None, 0, 0.0, "cpu", None, None, steps=3)
    assert out[0] > 0.0
    n_tb = train.tablebase_share(args, buf)
    assert n_tb > 0, "tablebase darslari partiyaga tushmadi"
    assert seen == [(8 - n_tb, n_tb)] * 3, f"tablebase ulushi noto'g'ri: {seen}"

def test_tablebase_records_are_optimal():
    tb = rs.Tablebase.generate_3piece()
    replay = rs.Replay(1, tablebase=1000)
    counts = replay.push_tablebase(tb, 600, 3, 11)
    recs = records(replay, "tablebase")
    assert sum(counts) == len(recs) and min(counts) > 0
    for r in recs:
        wdl, _ = tb.probe_fen(r.fen)
        assert r.z == {1: 0, 0: 1, -1: 2}[wdl] and r.q == wdl
        g = rs.GameState.from_fen(r.fen)
        assert set(r.policy) <= set(g.legal_actions())
        assert (r.plies_left == 0) == (r.z == 1), "faqat durangda mat masofasi noma'lum"
        if r.z == 0:
            for a in r.policy:
                child = g.clone()
                child.apply(a)
                assert child.winner() is not None or tb.probe_fen(child.fen())[0] == -1

def test_mlh_loss_ignores_unknown_plies_left():
    from network import MLH_SCALE
    pred = torch.full((4,), 0.5, requires_grad=True)
    target = torch.tensor([40.0, 80.0, 0.0, 0.0]) / MLH_SCALE
    known = (torch.tensor([40.0, 80.0, 0.0, 0.0]) > 0).float()
    ps = torch.nn.functional.smooth_l1_loss(pred, target.clamp(0, 1), reduction="none")
    masked = (ps * known).sum() / known.sum().clamp(min=1.0)
    unmasked = ps.mean()
    manual = ps[:2].mean()
    assert abs(masked.item() - manual.item()) < 1e-6, "maskalash noma'lumni chiqarmadi"
    assert abs(unmasked.item() - manual.item()) > 1e-4, (
        "test kuchsiz: maskasiz va maskali loss farqlanmadi"
    )

def test_mlh_mask_survives_all_unknown_batch():
    pred = torch.full((3,), 0.5, requires_grad=True)
    known = torch.zeros(3)
    ps = torch.nn.functional.smooth_l1_loss(pred, torch.zeros(3), reduction="none")
    loss = (ps * known).sum() / known.sum().clamp(min=1.0)
    assert loss.item() == 0.0, "to'liq noma'lum batch nolga tushmadi"
    loss.backward()
    assert torch.all(pred.grad == 0.0), "noma'lum batch gradient berdi"

def test_selfplay_plies_left_is_never_the_unknown_sentinel():
    from selfplay import SelfPlay
    from chess_engine import ACTION_SIZE
    def mock_eval(x):
        rng = np.random.default_rng(int(abs(x.sum() * 1000)) % (2**31))
        return (rng.normal(0, 0.1, size=(x.shape[0], ACTION_SIZE)).astype(np.float32),
                np.zeros(x.shape[0], dtype=np.float32))
    sp = SelfPlay(mock_eval, n_parallel=6, sims=24, temp_moves=8,
                  opening_random_plies=4, seed=5, forced_playout_k=2.0,
                  fast_sims=6, full_search_prob=0.3)
    pos, _ = play(sp, 6)
    assert len(pos) > 50, f"yozuv juda kam: {len(pos)}"
    vals = [r.plies_left for r in pos]
    assert min(vals) >= 1, "self-play plies_left 0 berdi — sentinel to'qnashdi"

def _tiny_run(tmp_path, *extra):
    import sys as _sys
    script = os.path.join(os.path.dirname(os.path.abspath(train.__file__)), "train.py")
    cmd = [_sys.executable, script, "--device", "cpu", "--precision", "fp32", "--no-compile",
           "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
           "--iterations", "1", "--games-per-iter", "2", "--parallel", "2",
           "--sims", "8", "--sims-final", "8", "--replay-ratio", "1",
           "--batch-size", "16",            "--ckpt-dir", str(tmp_path / "ck"), "--log-dir", "none", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)

def test_metrics_print_survives_a_skipped_training_phase(tmp_path):
    r = _tiny_run(tmp_path, "--min-buffer", "999999", "--buffer-size", "999999")
    assert "UnboundLocalError" not in r.stderr, r.stderr[-800:]
    assert r.returncode == 0, f"kod {r.returncode}: {r.stderr[-800:]}"
    assert "loss_mlh=0.0000" in r.stdout, f"METRICS qatori chiqmadi: {r.stdout[-500:]}"

def test_distillation_without_tablebase_warns_instead_of_silently_skipping(tmp_path):
    r = _tiny_run(tmp_path, "--min-buffer", "20", "--tb-distill-frac", "0.5")
    assert r.returncode == 0, f"kod {r.returncode}: {r.stderr[-800:]}"
    assert "--tablebase yo'q" in r.stdout, (
        f"tablebase'siz distillyatsiya jimgina o'tkazib yuborildi: {r.stdout[-600:]}"
    )
    assert "[tb-distill]" not in r.stdout, "tablebase yo'q, lekin distillyatsiya ishladi"

def test_fast_sims_above_sims_warns_that_cap_is_inert(capsys):
    a = _args(fast_sims=200, sims=128)
    config.validate_args(a, is_main=True)
    out = capsys.readouterr().out
    assert "playout cap ishlamaydi" in out, f"jimgina o'chish ogohlantirilmadi: {out!r}"

def test_fast_sims_with_full_prob_one_warns(capsys):
    a = _args(fast_sims=32, sims=128, full_search_prob=1.0)
    config.validate_args(a, is_main=True)
    assert "cap ishlamaydi" in capsys.readouterr().out

def test_sane_playout_cap_settings_are_quiet(capsys):
    a = _args(fast_sims=32, sims=128, full_search_prob=0.25)
    config.validate_args(a, is_main=True)
    out = capsys.readouterr().out
    assert "playout cap" not in out, f"to'g'ri sozlamada ogohlantirish chiqdi: {out!r}"

@pytest.mark.parametrize("bad", [
    {"value_blend": -0.01}, {"value_blend": 1.01},
    {"wdl_smoothing": -0.01}, {"wdl_smoothing": 1.0},
    {"mlh_weight": -0.1},
    {"fast_sims": -1},
    {"full_search_prob": -0.01}, {"full_search_prob": 1.01},
    {"forced_playout_k": -0.001},
    {"teacher_frac": 1.1}, {"teacher_steps": 0},
    {"teacher_mix": 1.5}, {"teacher_mix": -0.1},
    {"tb_distill_frac": -0.01}, {"tb_distill_frac": 1.0},
])
def test_validate_rejects_bad_new_mechanism_flags(bad):
    with pytest.raises(SystemExit):
        config.validate_args(_args(**bad), is_main=True)

@pytest.mark.parametrize("ok", [
    {"value_blend": 0.0}, {"value_blend": 1.0},
    {"wdl_smoothing": 0.0}, {"wdl_smoothing": 0.999},
    {"mlh_weight": 0.0}, {"fast_sims": 0},
    {"full_search_prob": 0.0}, {"full_search_prob": 1.0},
    {"forced_playout_k": 0.0}, {"forced_playout_k": 100.0},
    {"tb_distill_frac": 0.0}, {"teacher_frac": 1.0}, {"tb_distill_frac": 0.999},
])
def test_validate_accepts_new_mechanism_boundaries(ok):
    config.validate_args(_args(**ok), is_main=True)

def test_value_blend_warmup_starts_at_one_and_reaches_target():
    assert schedules.blend_at(0, 20, 0.7) == 1.0
    assert schedules.blend_at(20, 20, 0.7) == 0.7
    assert schedules.blend_at(100, 20, 0.7) == 0.7
    prev = 2.0
    for it in range(21):
        v = schedules.blend_at(it, 20, 0.7)
        assert 0.7 <= v <= 1.0, f"iter {it}: blend {v} oraliqdan chiqdi"
        assert v <= prev, f"iter {it}: ramp monoton emas"
        prev = v
    assert schedules.blend_at(0, 0, 0.7) == 0.7, "warmup=0 da ramp bo'lmasligi kerak"

def test_value_blend_warmup_removes_the_early_draw_bias():
    z = torch.tensor([0, 0, 1, 2])
    q = torch.zeros(4)
    early = train._wdl_soft_target(z, q, schedules.blend_at(0, 20, 0.7), 0.0).mean(0)
    late = train._wdl_soft_target(z, q, schedules.blend_at(20, 20, 0.7), 0.0).mean(0)
    raw = torch.nn.functional.one_hot(z, 3).float().mean(0)
    assert abs(early[1] - raw[1]) < 1e-6, "ramp boshida durang massasi siljidi"
    assert late[1] > raw[1] + 0.05, "test kuchsiz: keyinroq siljish ko'rinmadi"

def test_resume_from_incompatible_checkpoint_gives_a_clear_error(tmp_path):
    import hashlib
    from network import ChessNet
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith("mlh_head")}
    ck = {"model": sd,
          "hparams": {"d_model": 32, "n_layers": 1, "n_heads": 4, "dropout": 0.0},
          "meta": {"iter": 5, "elo": 1100}, "opt": None}
    ckdir = tmp_path / "ck"
    ckdir.mkdir()
    for name in ("latest.pt", "best.pt"):
        p = ckdir / name
        torch.save(ck, p)
        (ckdir / (name + ".sha256")).write_text(
            hashlib.sha256(p.read_bytes()).hexdigest())
    r = _tiny_run(tmp_path, "--min-buffer", "20")
    out = r.stdout + r.stderr
    assert r.returncode != 0, "mos kelmagan checkpoint bilan trening davom etdi"
    assert "Traceback" not in out, f"foydalanuvchiga xom traceback ko'rsatildi: {out[-400:]}"
    assert "mos kelmadi" in out, f"aniq xabar yo'q: {out[-400:]}"
    assert "Yechim" in out, "yechim ko'rsatilmadi"

def test_save_guard_retries_then_recovers(capsys):
    g = checkpoint.SaveGuard(limit=5, retries=2, delay=0.0)
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("Drive uzildi")
    assert g("latest.pt", flaky) is True, "qayta urinish ishlamadi"
    assert calls["n"] == 3, f"urinishlar soni {calls['n']}"
    assert g.consecutive == 0

def test_save_guard_keeps_training_after_one_failed_save(capsys):
    g = checkpoint.SaveGuard(limit=5, retries=0, delay=0.0)
    def always_fail(*a, **k):
        raise OSError("disk to'lgan")
    assert g("latest.pt", always_fail) is False
    out = capsys.readouterr().out
    assert "saqlanmadi" in out and "davom etadi" in out, out
    assert g.consecutive == 1

def test_save_guard_aborts_after_persistent_failures(capsys):
    g = checkpoint.SaveGuard(limit=3, retries=0, delay=0.0)
    def always_fail(*a, **k):
        raise OSError("Drive uzilgan")
    g("latest.pt", always_fail)
    g("latest.pt", always_fail)
    with pytest.raises(SystemExit) as ei:
        g("latest.pt", always_fail)
    msg = str(ei.value)
    assert "ketma-ket" in msg, msg
    assert "Yechim" in msg, f"yechim ko'rsatilmadi: {msg}"
    assert "force_remount" in msg, f"Drive tiklash yo'li ko'rsatilmadi: {msg}"

def test_save_guard_reports_recovery(capsys):
    g = checkpoint.SaveGuard(limit=5, retries=0, delay=0.0)
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("o'tkinchi")
    g("latest.pt", flaky)
    g("latest.pt", flaky)
    assert "TIKLANDI" in capsys.readouterr().out, "tiklanish xabari chiqmadi"

def test_resign_calibrator_waits_for_enough_samples():
    cal = train._ResignCalibrator(start=-0.85, target=0.05, window=30)
    thr = -0.85
    for _ in range(10):
        thr, note = cal.update(thr, checked=2, false_positives=2)
        assert note is None, "window to'lmasdan o'zgardi"
        assert thr == -0.85
    thr, note = cal.update(thr, checked=10, false_positives=10)
    assert note is not None, "window to'lgach ham o'zgarmadi"
    assert thr < -0.85, "yuqori noto'g'ri nisbatda chegara pasaymadi"

def test_resign_calibrator_is_two_sided():
    cal = train._ResignCalibrator(start=-0.85, target=0.05, window=10)
    thr, note = cal.update(-0.90, checked=10, false_positives=0)
    assert note is not None and thr > -0.90, "past nisbatda chegara ko'tarilmadi"

def test_resign_calibrator_never_exceeds_the_user_value():
    cal = train._ResignCalibrator(start=-0.85, target=0.05, window=10)
    thr = -0.85
    for _ in range(50):
        thr, _ = cal.update(thr, checked=10, false_positives=0)
    assert thr == -0.85, f"foydalanuvchi qiymatidan tajovuzkorroq bo'ldi: {thr}"

def test_resign_calibrator_is_stable_under_a_healthy_rate():
    rng = np.random.default_rng(0)
    cal = train._ResignCalibrator(start=-0.85, target=0.05, window=30)
    thr = -0.85
    for _ in range(900):
        checked = int(rng.integers(0, 3))
        fpos = int(rng.binomial(checked, 0.03)) if checked else 0
        thr, _ = cal.update(thr, checked, fpos)
    assert thr > -1.0, f"sog'lom nisbatda taslim o'chib qoldi: {thr}"
    assert thr == -0.85, f"sog'lom nisbatda chegara siljidi: {thr}"

def test_resign_fp_window_is_validated():
    for bad in (0, -1):
        with pytest.raises(SystemExit, match="resign-fp-window"):
            config.validate_args(_args(resign_fp_window=bad), is_main=True)
    config.validate_args(_args(resign_fp_window=1), is_main=True)

def test_blend_ramp_continues_correctly_after_resume():
    warmup, target = 20, 0.7
    full = [schedules.blend_at(i, warmup, target) for i in range(30)]
    resumed = [schedules.blend_at(i, warmup, target) for i in range(12, 30)]
    assert resumed == full[12:], "resume'dan keyin ramp boshqa qiymat berdi"
    assert full[12] < 1.0, "test kuchsiz: 12-iteratsiyada ramp hali boshlanmagan"
    assert full[0] == 1.0 and full[20] == target

def test_resign_ceiling_survives_a_resume_with_a_lowered_threshold(tmp_path):
    cli_value = -0.85
    cal = train._ResignCalibrator(start=cli_value, target=0.05, window=10)
    restored = -0.95
    thr = restored
    for _ in range(20):
        thr, _ = cal.update(thr, checked=10, false_positives=0)
    assert thr == cli_value, (
        f"chegara CLI qiymatiga qaytmadi: {thr} (kutilgan {cli_value})"
    )

def test_resign_calibrator_source_order_matches_main():
    import inspect
    src = inspect.getsource(train.main)
    i_cal = src.index("_ResignCalibrator(")
    i_restore = src.index("saved_rt")
    assert i_cal < i_restore, (
        "kontroller resume tiklashidan KEYIN yaratilgan — yuqori chegara "
        "pasaygan qiymatga qotib qoladi"
    )

def test_unreadable_tablebase_gives_a_clear_error(tmp_path):
    bad = tmp_path / "tb.bin"
    bad.write_bytes(b"")
    r = _tiny_run(tmp_path, "--min-buffer", "20", "--tablebase", str(bad))
    assert r.returncode != 0 and "Traceback" not in r.stderr
    assert "o'qilmadi" in r.stderr and "Yechim" in r.stderr
