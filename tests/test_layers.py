from __future__ import annotations

import os
import torch
import train
import config
import pytest
import tempfile
import checkpoint
import numpy as np
from network import ChessNet
import chess_engine_rs as rs
from selfplay import SelfPlay
from test_train import _args as _train_args
from inference import TorchEvaluator, wdl_to_value

def test_set_seed_deterministic_branch_runs():
    train.set_seed(123, deterministic=True)
    a = torch.randn(4)
    train.set_seed(123, deterministic=True)
    assert torch.equal(a, torch.randn(4)), "determinist seed takrorlanmadi"
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    train.set_seed(7, deterministic=False)
    c = torch.randn(4)
    train.set_seed(7, deterministic=False)
    assert torch.equal(c, torch.randn(4)), "oddiy seed takrorlanmadi"
    assert torch.backends.cudnn.benchmark is True

def test_setup_ddp_without_torchrun_returns_single_process(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    assert train.setup_ddp("cpu") == (0, 1, 0, "cpu", False)
    assert train.setup_ddp("cuda:1") == (0, 1, 0, "cuda:1", False)

def test_cleanup_ddp_is_safe_without_process_group():
    train.cleanup_ddp()
    train.cleanup_ddp()

def test_autotune_batch_returns_start_on_cpu():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    got = train.autotune_batch(net, "cpu", 512, False, torch.float32, 1e-3, 0.0)
    assert got == 512

def test_maybe_compile_disabled_returns_same_object():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    assert train.maybe_compile(net, False) is net

def test_logger_disabled_creates_no_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in (None, "", "none"):
        lg = train.Logger(d)
        lg.scalar("x", 1.0, 1)
        lg.close()
        assert lg.writer is None, f"{d!r} uchun logger o'chirilmagan"
    assert list(tmp_path.iterdir()) == [], "o'chirilgan logger katalog yaratdi"

def test_logger_enabled_writes_events(tmp_path):
    pytest.importorskip("torch.utils.tensorboard")
    d = tmp_path / "runs"
    lg = train.Logger(str(d))
    lg.scalar("loss/x", 0.5, 1)
    lg.close()
    assert d.is_dir() and any(d.iterdir()), "tensorboard fayli yozilmadi"

def test_network_num_params_matches_manual_count():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    assert net.num_params() == sum(p.numel() for p in net.parameters())
    assert net.num_params() > 0

def test_build_evaluator_onnx_branch():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from network import export_onnx
    from play import build_evaluator
    net = ChessNet(d_model=32, n_layers=1, n_heads=4).eval()
    path = os.path.join(tempfile.mkdtemp(), "m.onnx")
    export_onnx(net, path)
    ev = build_evaluator(None, path, "cpu")
    x = np.zeros((2, train.INPUT_SIZE), dtype=np.float32)
    logits, values = ev(x)
    assert np.asarray(logits).shape == (2, 4672)
    assert np.asarray(values).shape == (2,)

def test_build_evaluator_without_model_exits():
    from play import build_evaluator
    with pytest.raises(SystemExit):
        build_evaluator(None, None, "cpu")

def test_selfplay_stats_properties_and_progress_path(capsys):
    ev = TorchEvaluator(ChessNet(d_model=32, n_layers=1, n_heads=4), device="cpu")
    sp = SelfPlay(eval_fn=ev, sims=8, n_parallel=2, c_puct=1.6, fpu=0.2,
                  temp_moves=4, dirichlet_alpha=0.3, dirichlet_eps=0.25,
                  opening_random_plies=2, leaves_per_wave=4, seed=3,
                  resign_threshold=-0.9, resign_playthrough=0.5)
    n, st = sp.play_games(2, rs.Replay(10_000), show_progress=True)
    assert st.games == 2
    assert 0.0 <= st.resign_rate <= 1.0
    assert 0.0 <= st.draw_rate <= 1.0
    assert st.avg_length > 0
    assert n > 0

def test_wdl_to_value_rejects_wrong_width():
    with pytest.raises(ValueError, match="3 ta logit"):
        wdl_to_value(np.zeros((2, 2), dtype=np.float32))

def _layer_args(**kw):
    import argparse
    base = {
        "batch_size": 8, "accum_steps": 1, "train_steps": 3, "warmup_steps": 0,
        "lr": 1e-3, "lr_min": 1e-5, "weight_decay": 1e-4, "grad_clip": 1.0,
        "policy_weight": 1.0, "value_weight": 1.0, "label_smoothing": 0.0,
        "precision": "fp32",
        "value_blend": 0.7, "value_blend_warmup": 20, "wdl_smoothing": 0.02, "mlh_weight": 0.1,
        "resign_fp_window": 30,
        "tb_distill_frac": 0.0, "tb_distill_pool": 0,
    }
    base.update(kw)
    return argparse.Namespace(**base)

def _layer_buffer(n=48):
    g = rs.GameState()
    acts = g.legal_actions()
    buf = rs.Replay(200)
    buf.push("selfplay", [([g.fen()], acts, [1.0 / len(acts)] * len(acts), i % 3, 0.0, 40,
                           False, False) for i in range(n)])
    return buf

def _run_phase(net, args, buffer, ema=None, logger=None, guard=None):
    opt = torch.optim.AdamW(train.param_groups(net, args.weight_decay), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return train.train_phase(net, net, opt, scaler, buffer, args,
                             np.random.default_rng(0), guard, 0, 0.0, "cpu", ema, logger, steps=args.train_steps)

def test_train_phase_label_smoothing_branch():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    ploss, wloss, macc, wacc, mloss, step = _run_phase(
        net, _layer_args(label_smoothing=0.1), _layer_buffer())
    assert step == 3
    assert np.isfinite(ploss) and np.isfinite(wloss) and np.isfinite(mloss)

def test_train_phase_updates_ema():
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    ema = train.EMA(net, decay=0.5)
    k = next(iter(ema.shadow))
    before = ema.shadow[k].clone()
    _run_phase(net, _layer_args(), _layer_buffer(), ema=ema)
    assert not torch.equal(before, ema.shadow[k]), "EMA yangilanmadi"

def test_train_phase_writes_to_logger(tmp_path):
    pytest.importorskip("torch.utils.tensorboard")
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    lg = train.Logger(str(tmp_path / "runs"))
    _run_phase(net, _layer_args(), _layer_buffer(), logger=lg)
    lg.close()
    assert any((tmp_path / "runs").iterdir()), "logger hech narsa yozmadi"

def test_train_phase_calls_thermal_guard():
    from safety import ThermalGuard
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    guard = ThermalGuard(gpu_max=200, gpu_resume=190, check_seconds=0.0)
    calls = {"n": 0}
    real = guard.periodic_check
    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    guard.periodic_check = counted
    _run_phase(net, _layer_args(), _layer_buffer(), guard=guard)
    assert calls["n"] == 3, f"guard har qadamda chaqirilmadi: {calls['n']}"

def test_train_phase_recovers_from_out_of_memory(capsys):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    real_forward = net.forward
    state = {"n": 0}
    def flaky(x):
        state["n"] += 1
        if state["n"] == 1:
            raise torch.OutOfMemoryError("sinov uchun OOM")
        return real_forward(x)
    net.forward = flaky
    ploss, wloss, macc, wacc, mloss, step = _run_phase(net, _layer_args(train_steps=3),
                                                _layer_buffer())
    out = capsys.readouterr().out
    assert "OOM" in out, "OOM ogohlantirishi chiqmadi"
    assert step >= 1, "OOM dan keyin trening davom etmadi"

def test_setup_and_cleanup_ddp_with_gloo(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29517")
    rank, world, local, device, is_ddp = train.setup_ddp("cpu")
    try:
        assert (rank, world, local, is_ddp) == (0, 1, 0, True)
        assert torch.distributed.is_initialized()
    finally:
        train.cleanup_ddp()
    assert not torch.distributed.is_initialized()

def test_onnx_evaluator_prefers_gpu_provider_when_present(monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort
    from network import export_onnx
    from inference import OnnxEvaluator
    net = ChessNet(d_model=32, n_layers=1, n_heads=4).eval()
    path = os.path.join(tempfile.mkdtemp(), "m.onnx")
    export_onnx(net, path)
    monkeypatch.setattr(
        ort, "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    ev = OnnxEvaluator(path, prefer_gpu=True)
    assert ev is not None

def test_checkpoint_digest_detects_single_byte_corruption(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    p = str(tmp_path / "c.pt")
    checkpoint.save_ckpt(p, net, opt, {"iter": 1, "elo": 1000.0})
    assert os.path.exists(p + ".sha256"), "sidecar yozilmadi"
    assert checkpoint.load_ckpt(p)["meta"]["iter"] == 1
    with open(p, "rb") as f:
        raw = bytearray(f.read())
    raw[len(raw) // 2] ^= 0xFF
    with open(p, "wb") as f:
        f.write(bytes(raw))
    with pytest.raises(RuntimeError, match="buzilgan"):
        checkpoint.load_ckpt(p)

def test_missing_digest_is_tolerated(tmp_path):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    opt = torch.optim.AdamW(train.param_groups(net, 1e-4), lr=1e-3)
    p = str(tmp_path / "c.pt")
    checkpoint.save_ckpt(p, net, opt, {"iter": 3, "elo": 1100.0})
    os.remove(p + ".sha256")
    assert checkpoint.load_ckpt(p)["meta"]["iter"] == 3, "sidecarsiz eski ckpt rad etildi"

def test_corrupt_latest_ckpt_stops_training_instead_of_silently_restarting(tmp_path):
    import sys
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ck = str(tmp_path / "ck")
    base = [sys.executable, os.path.join(root, "train.py"), "--device", "cpu",
            "--d-model", "32", "--n-layers", "1", "--n-heads", "4",
            "--games-per-iter", "2", "--parallel", "2", "--sims", "6",
            "--min-buffer", "40", "--replay-ratio", "1", "--batch-size", "8",
            "--ckpt-dir", ck, "--log-dir", "none",
            "--buffer-size", "200000", "--min-buffer", "100000"]
    r = subprocess.run([*base, "--iterations", "1"], cwd=root,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-400:]
    latest = os.path.join(ck, "latest.pt")
    assert os.path.exists(latest + ".sha256")
    with open(latest, "rb") as f:
        raw = bytearray(f.read())
    raw[len(raw) // 2] ^= 0xFF
    with open(latest, "wb") as f:
        f.write(bytes(raw))
    r2 = subprocess.run([*base, "--iterations", "2"], cwd=root,
                        capture_output=True, text=True, timeout=600)
    out = r2.stdout + r2.stderr
    assert r2.returncode != 0, "buzilgan checkpoint bilan trening davom etdi"
    assert "buzilgan" in out and "TO'XTATILDI" in out
    assert "[METRICS]" not in out, "buzilgan ckpt bilan iteratsiya bajarildi"

def test_gamestate_accessors_match_python_chess():
    import chess
    for fen, want_player in [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1),
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", -1),
    ]:
        g = rs.GameState.from_fen(fen)
        assert g.player == want_player
        assert g.ply == 0
        bl = g.board_list()
        assert len(bl) == 64
        pb = chess.Board(fen)
        assert sum(1 for v in bl if v != 0) == len(pb.piece_map())
        for sq, piece in pb.piece_map().items():
            got = bl[sq]
            assert (got > 0) == (piece.color == chess.WHITE), f"rang xato: {sq}"
            assert abs(got) in range(1, 7), f"dona kodi diapazondan tashqari: {got}"
    g = rs.GameState()
    before = g.ply
    g.apply(g.legal_actions()[0])
    assert g.ply == before + 1
    assert g.player == -1

def test_tablebase_load_and_num_tables_roundtrip(tmp_path):
    gen = rs.Tablebase.generate_3piece()
    p = str(tmp_path / "tb3.bin")
    gen.save(p)
    loaded = rs.Tablebase.load(p)
    assert loaded.num_tables() == gen.num_tables() == 11
    fen = "8/8/8/8/8/8/4k3/K6R w - - 0 1"
    assert loaded.probe_fen(fen) == gen.probe_fen(fen)

def _drive_forest(seed_fen, sims, lpw, par=2, target=2, iters=6000):
    A = rs.action_size()
    f = rs.SelfPlayForest(par, target, sims, 1.6, 0.3, 0.25, 4, 0, lpw, 7, False,
                          0.2, -1.0, 0.0)
    seeded = f.seed_fen(seed_fen) if seed_fen else None
    rng = np.random.default_rng(0)
    it = 0
    while not f.is_done() and it < iters:
        x = f.collect()
        n = x.shape[0]
        f.apply(rng.random((n, A), dtype=np.float32) if n else np.zeros((0, A), np.float32),
                np.zeros(n, np.float32))
        it += 1
    return f, it, seeded

def test_forest_handles_terminal_roots_and_wide_waves():
    cases = [
        (None, 48, 48),
        (None, 8, 64),
        ("8/8/8/8/8/5k2/6q1/7K w - - 0 1", 32, 16),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 32, 16),
        ("7k/5Q2/5K2/8/8/8/8/8 b - - 0 1", 32, 16),
        ("8/8/8/8/8/8/4k3/K6R w - - 0 1", 96, 32),
    ]
    for fen, sims, lpw in cases:
        f, it, seeded = _drive_forest(fen, sims, lpw)
        assert f.is_done(), f"forest tugamadi: fen={fen} sims={sims} lpw={lpw} iter={it}"
        if fen:
            assert seeded is True, f"seed_fen qabul qilinmadi: {fen}"
        games = f.white_wins + f.draws + f.black_wins
        assert games >= 1, f"birorta o'yin tugamadi: {fen}"
        _checked, errors = f.check_integrity()
        assert errors == 0, f"daraxt integrity xatosi: {errors} ({fen})"
        replay = rs.Replay(10_000)
        assert replay.push_selfplay(f) == replay.size()

def test_forest_rejects_bad_seed_fen():
    f = rs.SelfPlayForest(2, 2, 8, 1.6, 0.3, 0.25, 4, 0, 4, 7, False, 0.2, -1.0, 0.0)
    assert f.seed_fen("mutlaqo-fen-emas") is False
    assert f.seed_fen("8/8/8/8/8/8/7k/K6R w - - 0 1") is False, \
        "noqonuniy pozitsiya qabul qilindi"

def test_architecture_flags_are_validated_with_clear_messages():
    for kw, needle in [
        ({"n_layers": 0}, "--n-layers kamida 1"),
        ({"n_heads": 0}, "--n-heads kamida 1"),
        ({"d_model": 0}, "--d-model kamida 1"),
        ({"d_model": 100, "n_heads": 8}, "qoldiqsiz"),
    ]:
        with pytest.raises(SystemExit, match=needle):
            config.validate_args(_train_args(**kw), is_main=True)

def test_valid_architecture_flags_pass_validation():
    for d, layers, heads in [(256, 6, 8), (256, 8, 8), (384, 12, 8), (64, 1, 4)]:
        config.validate_args(_train_args(d_model=d, n_layers=layers, n_heads=heads), is_main=True)
        net = ChessNet(d_model=d, n_layers=layers, n_heads=heads)
        assert net.hparams["n_layers"] == layers
        assert len(net.blocks) == layers, "n_layers blok soniga mos kelmadi"

def test_export_onnx_flag_fails_fast_when_onnx_missing(monkeypatch):
    import importlib.util as u
    real = u.find_spec
    monkeypatch.setattr(
        u, "find_spec",
        lambda n, *a, **k: None if n in ("onnx", "onnxscript") else real(n, *a, **k))
    with pytest.raises(SystemExit, match="onnx"):
        config.validate_args(_train_args(export_onnx=True), is_main=True)

def test_export_onnx_flag_passes_when_onnx_present():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    config.validate_args(_train_args(export_onnx=True), is_main=True)

def test_validate_ignores_onnx_when_flag_off():
    config.validate_args(_train_args(export_onnx=False), is_main=True)

def test_setup_ddp_rejects_local_rank_above_gpu_count(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SystemExit, match="nproc_per_node"):
        train.setup_ddp("cuda")

def test_setup_ddp_keeps_requested_cpu_even_when_gpu_exists(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    backends = []
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda backend: backends.append(backend))
    assert train.setup_ddp("cpu") == (1, 2, 1, "cpu", True)
    assert backends == ["gloo"]

def test_gamestate_status_reports_every_outcome():
    cases = [
        ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", -1, "qora yutdi"),
        ("8/8/8/8/8/5KQk/8/8 b - - 0 1", 1, "oq yutdi"),
        ("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1", 0, "pat"),
        ("8/8/8/4k3/8/8/4K3/7B w - - 0 1", 0, "yetarsiz material"),
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", None, "davom etadi"),
    ]
    for fen, want, lab in cases:
        g = rs.GameState.from_fen(fen)
        res, acts = g.status()
        assert res == want, f"{lab}: {res} != {want} ({fen})"
        if want is None:
            assert len(acts) > 0, f"{lab}: qonuniy yurishlar yo'q"
        else:
            assert acts == [], f"{lab}: tugagan o'yinda yurishlar qaytdi"
        assert g.winner() == want, f"{lab}: winner() status() bilan mos emas"

def test_forest_collect_after_done_is_safe():
    A = rs.action_size()
    f = rs.SelfPlayForest(1, 1, 8, 1.6, 0.3, 0.0, 0, 0, 4, 9, False, 0.2, -1.0, 0.0)
    assert f.seed_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    rng = np.random.default_rng(0)
    it = 0
    while not f.is_done() and it < 2000:
        x = f.collect()
        n = x.shape[0]
        f.apply(rng.random((n, A), dtype=np.float32) if n else np.zeros((0, A), np.float32),
                np.zeros(n, np.float32))
        it += 1
    assert f.is_done()
    for _ in range(3):
        x = f.collect()
        assert x.shape[0] == 0, "tugagandan keyin barg qaytdi"
        f.apply(np.zeros((0, A), np.float32), np.zeros(0, np.float32))
    checked, errors = f.check_integrity()
    assert errors == 0
