from __future__ import annotations

import torch
import pytest
import numpy as np
import chess_engine_rs as rs
from network import ChessNet, export_onnx
from inference import (
    OnnxEvaluator,
    TorchEvaluator,
    build_network_from_ckpt,
    load_ckpt,
    wdl_to_value,
)

INPUT = rs.input_size()
ACTION = rs.action_size()

@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    p = tmp_path_factory.mktemp("ck") / "m.pt"
    torch.save({"model": net.state_dict(), "hparams": net.hparams}, p)
    return str(p), net

def test_load_ckpt_reads_valid_checkpoint(ckpt):
    path, net = ckpt
    ck = load_ckpt(path)
    assert ck["hparams"] == net.hparams
    assert "model" in ck

def test_load_ckpt_refuses_unsafe_pickle_by_default(tmp_path, monkeypatch):
    p = tmp_path / "unsafe.pt"
    class Payload:
        def __reduce__(self):
            return (print, ("zararli",))
    torch.save({"model": Payload()}, p)
    monkeypatch.delenv("ALLOW_UNSAFE_CKPT", raising=False)
    with pytest.raises(RuntimeError, match="ALLOW_UNSAFE_CKPT"):
        load_ckpt(str(p))

def test_load_ckpt_allows_unsafe_pickle_with_env(tmp_path, monkeypatch):
    import argparse as _argparse
    p = tmp_path / "legacy.pt"
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    torch.save(
        {"model": net.state_dict(), "hparams": net.hparams,
         "args": _argparse.Namespace(lr=0.001)},
        p,
    )
    monkeypatch.delenv("ALLOW_UNSAFE_CKPT", raising=False)
    with pytest.raises(RuntimeError, match="ALLOW_UNSAFE_CKPT"):
        load_ckpt(str(p))
    monkeypatch.setenv("ALLOW_UNSAFE_CKPT", "1")
    ck = load_ckpt(str(p))
    assert ck["args"].lr == 0.001

def test_build_network_from_ckpt_restores_weights(ckpt):
    path, net = ckpt
    restored, ck = build_network_from_ckpt(path)
    assert not restored.training, "model eval rejimida bo'lishi kerak"
    x = torch.randn(2, INPUT)
    net.eval()
    with torch.no_grad():
        assert torch.allclose(net(x)[0], restored(x)[0], atol=1e-6)
    assert ck["hparams"] == net.hparams

def test_evaluator_output_shapes_and_range(ckpt):
    _, net = ckpt
    ev = TorchEvaluator(net, "cpu")
    logits, values = ev(np.random.randn(5, INPUT).astype(np.float32))
    assert logits.shape == (5, ACTION)
    assert values.shape == (5,)
    assert np.all(np.abs(values) <= 1.0 + 1e-6)

def test_evaluator_ensure_device_moves_model_back(ckpt):
    _, net = ckpt
    ev = TorchEvaluator(net, "cpu")
    ev.ensure_device()
    assert next(ev.net.parameters()).device.type == "cpu"
    ev(np.zeros((1, INPUT), dtype=np.float32))

def test_evaluator_forces_eval_mode(ckpt):
    _, net = ckpt
    net.train()
    ev = TorchEvaluator(net, "cpu")
    ev(np.zeros((2, INPUT), dtype=np.float32))
    assert not net.training, "inference train rejimida ketdi (dropout faol bo'lardi)"

def test_evaluator_accepts_non_contiguous_input(ckpt):
    _, net = ckpt
    ev = TorchEvaluator(net, "cpu")
    x = np.random.randn(4, INPUT * 2).astype(np.float32)[:, ::2]
    assert not x.flags["C_CONTIGUOUS"]
    logits, _ = ev(x)
    assert logits.shape == (4, ACTION)

@pytest.mark.parametrize("logits,expected", [
    ([10.0, 0.0, 0.0], 1.0),
    ([0.0, 0.0, 10.0], -1.0),
    ([0.0, 10.0, 0.0], 0.0),
])
def test_wdl_to_value_extremes(logits, expected):
    v = wdl_to_value(np.array([logits], dtype=np.float32))[0]
    assert abs(v - expected) < 0.01

def test_wdl_to_value_is_shift_invariant():
    a = wdl_to_value(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
    b = wdl_to_value(np.array([[101.0, 102.0, 103.0]], dtype=np.float32))
    assert np.allclose(a, b, atol=1e-5)

def test_onnx_evaluator_cpu_fallback_warns(ckpt, tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    _, net = ckpt
    p = str(tmp_path / "m.onnx")
    export_onnx(net, p)
    ev = OnnxEvaluator(p, prefer_gpu=True)
    out = capsys.readouterr().out
    import onnxruntime as ort
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        assert "OGOHLANTIRISH" in out
    assert ev.ensure_device() is None
    logits, values = ev(np.random.randn(3, INPUT).astype(np.float32))
    assert logits.shape == (3, ACTION) and values.shape == (3,)

def test_onnx_matches_torch_after_reload(ckpt, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    path, net = ckpt
    p = str(tmp_path / "m.onnx")
    export_onnx(net, p)
    restored, _ = build_network_from_ckpt(path)
    te = TorchEvaluator(restored, "cpu")
    oe = OnnxEvaluator(p, prefer_gpu=False)
    x = np.random.randn(4, INPUT).astype(np.float32)
    assert np.abs(te(x)[0] - oe(x)[0]).max() < 1e-3

_NO_CUDA = not torch.cuda.is_available()
_CUDA_ONLY = pytest.mark.skipif(_NO_CUDA, reason="CUDA GPU kerak")

def _net():
    from network import ChessNet
    torch.manual_seed(0)
    return ChessNet(d_model=64, n_layers=2, n_heads=4)

@_CUDA_ONLY
def test_torch_evaluator_amp_and_ensure_device():
    net = _net()
    ev = TorchEvaluator(net, "cuda", use_amp=True, amp_dtype=torch.float16)
    x = np.random.default_rng(4).random((4, rs.input_size()), dtype=np.float32)
    assert ev(x)[0].shape == (4, rs.action_size())
    ev.net = ev.net.cpu()
    ev.ensure_device()
    assert next(ev.net.parameters()).device.type == "cuda"
    assert np.all(np.isfinite(ev(x)[0]))
