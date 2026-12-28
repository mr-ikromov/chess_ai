import os
import pytest
import tempfile
import numpy as np

def test_forward_shapes():
    import torch
    from network import ChessNet
    from chess_engine import ACTION_SIZE, INPUT_SIZE
    net = ChessNet(d_model=64, n_layers=2, n_heads=4)
    x = torch.randn(5, INPUT_SIZE)
    pol, wdl, mlh = net(x)
    assert pol.shape == (5, ACTION_SIZE)
    assert wdl.shape == (5, 3)

def test_gradient_flow():
    import torch
    from network import ChessNet
    from chess_engine import INPUT_SIZE
    net = ChessNet(d_model=64, n_layers=2, n_heads=4)
    pol, wdl, mlh = net(torch.randn(4, INPUT_SIZE))
    (pol.sum() + wdl.sum() + mlh.sum()).backward()
    grads = [
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in net.parameters()
        if p.requires_grad
    ]
    assert all(grads) and len(grads) > 0

def test_onnx_export_and_evaluator():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from network import ChessNet, export_onnx
    from chess_engine import ACTION_SIZE, INPUT_SIZE
    from inference import OnnxEvaluator, TorchEvaluator
    net = ChessNet(d_model=64, n_layers=2, n_heads=4)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "m.onnx")
    export_onnx(net, p)
    assert os.path.exists(p)
    x = np.random.randn(3, INPUT_SIZE).astype(np.float32)
    ev = OnnxEvaluator(p)
    logits, vals = ev(x)
    assert logits.shape == (3, ACTION_SIZE) and vals.shape == (3,)
    te = TorchEvaluator(net, "cpu")
    _, v2 = te(x)
    assert np.all(np.abs(vals) <= 1.0 + 1e-4) and np.all(np.abs(v2) <= 1.0 + 1e-4)

def test_wdl_to_value():
    from inference import wdl_to_value
    win = wdl_to_value(np.array([[10.0, 0.0, 0.0]], dtype=np.float32))[0]
    loss = wdl_to_value(np.array([[0.0, 0.0, 10.0]], dtype=np.float32))[0]
    assert win > 0.9 and loss < -0.9

def test_end_to_end_training_pipeline():
    import torch
    import chess_engine_rs as rs
    from selfplay import SelfPlay
    import torch.nn.functional as F
    from inference import TorchEvaluator
    from network import INPUT_SIZE, ChessNet
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    ev = TorchEvaluator(net, "cpu")
    sp = SelfPlay(ev, n_parallel=2, sims=8, temp_moves=4,
                  opening_random_plies=2, leaves_per_wave=2, seed=0)
    replay = rs.Replay(10000)
    n, stats = sp.play_games(2, replay, show_progress=False)
    assert n == replay.size() > 0 and stats.games == 2
    batch = replay.batch(0, selfplay=8)
    assert batch["x"].shape == (8, INPUT_SIZE)
    x, pi, legal, z = (torch.from_numpy(batch[k]) for k in ("x", "pi", "legal", "z"))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    net.train()
    before = None
    for _ in range(3):
        logits, wdl, _ = net(x)
        loss = -(pi * F.log_softmax(logits, dim=1)).sum(1).mean() + F.cross_entropy(wdl, z)
        if before is None:
            before = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert loss.item() < before, "yo'qotish pasaymadi — trening qadami ishlamayapti"
    assert torch.all(pi * (1.0 - legal) == 0.0)
    assert rs.action_size() == logits.shape[1]

def test_wdl_to_value_rejects_wrong_width():
    import pytest
    import numpy as np
    from inference import wdl_to_value
    with pytest.raises(ValueError):
        wdl_to_value(np.zeros((2, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        wdl_to_value(np.zeros((2, 2), dtype=np.float32))
    assert wdl_to_value(np.zeros((2, 3), dtype=np.float32)).shape == (2,)
    assert wdl_to_value(np.zeros(3, dtype=np.float32)).shape == ()

def test_onnx_export_reports_the_failure(monkeypatch, tmp_path):
    import torch
    import pytest
    from network import ChessNet, export_onnx
    def always_boom(*a, **k):
        raise RuntimeError("onnxscript yo'q")
    monkeypatch.setattr(torch.onnx, "export", always_boom)
    with pytest.raises(RuntimeError, match="onnxscript"):
        export_onnx(ChessNet(d_model=32, n_layers=1, n_heads=4),
                    str(tmp_path / "x.onnx"))

def test_onnx_export_restores_device_and_mode(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from network import ChessNet, export_onnx
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    net.train()
    export_onnx(net, str(tmp_path / "m.onnx"))
    assert net.training, "eksport modelni eval rejimida qoldirdi"
    assert next(net.parameters()).device.type == "cpu"

def test_dropout_active_in_train_mode_and_off_in_eval():
    import torch
    from network import ChessNet
    from chess_engine import INPUT_SIZE
    torch.manual_seed(0)
    net = ChessNet(d_model=32, n_layers=2, n_heads=4, dropout=0.5)
    x = torch.randn(4, INPUT_SIZE)
    net.eval()
    with torch.no_grad():
        a = net(x)[0]
        b = net(x)[0]
    assert torch.equal(a, b), "eval rejimda dropout o'chmagan — natija deterministik emas"
    net.train()
    with torch.no_grad():
        c = net(x)[0]
        d = net(x)[0]
    assert not torch.equal(c, d), "train rejimda dropout ishlamadi"

def test_dropout_zero_is_deterministic_in_train_mode():
    import torch
    from network import ChessNet
    from chess_engine import INPUT_SIZE
    torch.manual_seed(0)
    net = ChessNet(d_model=32, n_layers=2, n_heads=4, dropout=0.0)
    net.train()
    x = torch.randn(4, INPUT_SIZE)
    with torch.no_grad():
        a = net(x)[0]
        b = net(x)[0]
    assert torch.equal(a, b), "dropout=0 bo'lsa ham train rejimi tasodifiy"

def test_onnx_export_names_all_three_outputs(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import torch
    from network import ChessNet, export_onnx
    from chess_engine import ACTION_SIZE, INPUT_SIZE
    path = str(tmp_path / "m.onnx")
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    export_onnx(net, path)
    graph = onnx.load(path).graph
    names = [o.name for o in graph.output]
    assert names == ["policy_logits", "wdl_logits", "moves_left"], (
        f"ONNX chiqish nomlari kutilganidan farq qiladi: {names}"
    )
    sess = ort.InferenceSession(path)
    x = np.zeros((3, INPUT_SIZE), dtype=np.float32)
    pol, wdl, mlh = sess.run(["policy_logits", "wdl_logits", "moves_left"], {"x": x})
    assert pol.shape == (3, ACTION_SIZE)
    assert wdl.shape == (3, 3)
    assert mlh.shape == (3,)
    net.eval()
    with torch.no_grad():
        t_pol, t_wdl, t_mlh = net(torch.from_numpy(x))
    assert np.allclose(pol, t_pol.numpy(), atol=1e-3), "ONNX policy torch'dan farq qiladi"
    assert np.allclose(wdl, t_wdl.numpy(), atol=1e-4), "ONNX wdl torch'dan farq qiladi"
    assert np.allclose(mlh, t_mlh.numpy(), atol=1e-4), "ONNX moves_left torch'dan farq qiladi"
    assert np.all((mlh >= 0.0) & (mlh <= 1.0)), "moves_left 0..1 dan chiqdi"

def test_onnx_export_writes_external_data_sidecar(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import shutil
    from network import ChessNet, export_onnx
    path = tmp_path / "m.onnx"
    export_onnx(ChessNet(d_model=32, n_layers=1, n_heads=4), str(path))
    data = tmp_path / "m.onnx.data"
    assert path.exists(), "onnx fayli yo'q"
    assert data.exists(), "tashqi vaznlar fayli yo'q — hujjatdagi ogohlantirish eskirgan"
    ort.InferenceSession(str(path))
    solo = tmp_path / "solo" / "m.onnx"
    solo.parent.mkdir()
    shutil.copy(path, solo)
    with pytest.raises(Exception, match="(?i)external data|tensorprotoutils|fail"):
        ort.InferenceSession(str(solo))

def test_mlh_encode_formula():
    import torch
    from network import MLH_SCALE, mlh_encode
    plies = torch.tensor([0.0, 1.0, 18.0, 64.0, 200.0, 512.0])
    enc = mlh_encode(plies)
    assert torch.all((enc >= 0.0) & (enc <= 1.0)), f"target oraliqdan chiqdi: {enc}"
    assert torch.allclose(enc ** 2 * MLH_SCALE, plies, atol=1e-3)
    assert enc[0] == 0.0
    assert abs(enc[-1] - 1.0) < 1e-6, "MAX_PLIES da target 1.0 bo'lishi kerak"
    assert MLH_SCALE == 512.0

def test_mlh_encode_is_monotonic_and_saturation_free():
    import numpy as np
    from network import MLH_SCALE, mlh_encode
    plies = np.arange(0, int(MLH_SCALE) + 1, dtype=np.float32)
    enc = mlh_encode(plies)
    assert np.all(np.diff(enc) > 0), "kodlash monoton emas"
    assert (enc >= 1.0).sum() == 1, "1.0 ga faqat MAX_PLIES tegishi kerak"

def test_mlh_encode_gives_endgames_more_resolution_than_linear():
    import numpy as np
    from network import MLH_SCALE, mlh_encode
    for ply in (5.0, 18.0, 64.0):
        step_sqrt = float(mlh_encode(np.float32(ply + 1)) - mlh_encode(np.float32(ply)))
        step_linear = 1.0 / MLH_SCALE
        assert step_sqrt > step_linear, (
            f"{ply:.0f} ply da sqrt chiziqlidan aniqroq emas: "
            f"{step_sqrt:.5f} vs {step_linear:.5f}"
        )
    step_long = float(mlh_encode(np.float32(401)) - mlh_encode(np.float32(400)))
    assert step_long < 1.0 / MLH_SCALE, "uzun gorizontda narx ko'rinmadi"

SIZES = [(8, 1, 1), (16, 1, 4), (48, 3, 6), (96, 2, 3), (256, 6, 8)]

@pytest.mark.parametrize("d, layers, heads", SIZES)
def test_any_model_size_learns_saves_and_exports(d, layers, heads, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    import torch
    import chess_engine_rs as rs
    import torch.nn.functional as F
    from network import ChessNet, export_onnx
    from inference import build_network_from_ckpt
    torch.manual_seed(0)
    replay = rs.Replay(2000, tablebase=2000)
    replay.push_tablebase(rs.Tablebase.generate_3piece(), 64, 3, 1)
    b = replay.batch(0, tablebase=16)
    x, pi, z = torch.from_numpy(b["x"]), torch.from_numpy(b["pi"]), torch.from_numpy(b["z"])
    net = ChessNet(d_model=d, n_layers=layers, n_heads=heads)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    losses = []
    for _ in range(25):
        pol, wdl, _ = net(x)
        loss = -(pi * F.log_softmax(pol, 1)).sum(1).mean() + F.cross_entropy(wdl, z.long())
        opt.zero_grad()
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.5, losses
    path = str(tmp_path / "m.pt")
    torch.save({"model": net.state_dict(), "hparams": net.hparams}, path)
    again, _ = build_network_from_ckpt(path)
    net.eval()
    with torch.no_grad():
        want = [t.numpy() for t in net(x[:3])]
        assert all(np.array_equal(a, t.numpy()) for a, t in zip(want, again(x[:3]), strict=True))
    onnx_path = str(tmp_path / "m.onnx")
    export_onnx(net, onnx_path)
    got = ort.InferenceSession(onnx_path).run(None, {"x": b["x"][:3]})
    for a, g in zip(want, got, strict=True):
        assert np.allclose(a, g, atol=2e-3, rtol=1e-3)

def test_policy_head_scores_the_right_squares():
    import chess
    import torch
    import chess_engine_rs as rs
    from network import NO_MOVE, PolicyHead
    head = PolicyHead(64)
    torch.nn.init.zeros_(head.under.weight)
    with torch.no_grad():
        head.src.weight.copy_(torch.eye(64))
        head.dst.weight.copy_(torch.arange(64 * 64).float().view(64, 64))
        for lin in (head.src, head.dst):
            lin.bias.zero_()
        head.under.bias.copy_(torch.tensor([0.1, 0.2, 0.3]))
        logits = head(torch.eye(64).unsqueeze(0))[0] / head.scale
    for fen in ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "1r2k3/P7/8/8/8/8/2p4p/1N2K1R1 b - - 0 1", "1r2k3/P7/8/8/8/8/2p4p/1N2K1R1 w - - 0 1"):
        b = chess.Board(fen)
        flip = 0 if b.turn else 56
        want = set()
        for m in b.legal_moves:
            extra = {2: 0.1, 3: 0.2, 4: 0.3}.get(m.promotion, 0.0) / head.scale
            want.add(round((m.from_square ^ flip) * 64 + (m.to_square ^ flip) + extra, 1))
        got = {round(logits[a].item(), 1) for a in rs.GameState.from_fen(fen).legal_actions()}
        assert got == want, fen
    assert int((logits * head.scale <= NO_MOVE / 2).sum()) == 4672 - 1858

def test_old_checkpoint_gives_a_clear_error(tmp_path):
    import torch
    from inference import build_network_from_ckpt
    path = str(tmp_path / "old.pt")
    hp = {"d_model": 32, "n_layers": 1, "n_heads": 4, "dropout": 0.0}
    torch.save({"model": {"cls": torch.zeros(1, 1, 32)}, "hparams": hp}, path)
    with pytest.raises(RuntimeError, match="eski"):
        build_network_from_ckpt(path)
