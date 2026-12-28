from __future__ import annotations

import os
import numpy as np
from typing import Any
from collections.abc import Callable

EvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

def wdl_to_value(wdl_logits: np.ndarray) -> np.ndarray:
    if wdl_logits.shape[-1] != 3:
        raise ValueError(f"wdl_to_value 3 ta logit kutadi (Win/Draw/Loss), berildi: {wdl_logits.shape}")
    z = wdl_logits - wdl_logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return (p[..., 0] - p[..., 2]).astype(np.float32)

def load_ckpt(path: str) -> dict[str, Any]:
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if os.environ.get("ALLOW_UNSAFE_CKPT") != "1":
            raise RuntimeError(
                f"Checkpoint weights_only=True bilan yuklanmadi ({e}). Ishonchsiz "
                f"checkpoint kod bajarilishi xavfini tug'diradi. Manbaga ishonsangiz "
                f"ALLOW_UNSAFE_CKPT=1 qo'ying."
            ) from e
        return torch.load(path, map_location="cpu", weights_only=False)

def build_network_from_ckpt(path: str):
    from network import ChessNet
    ckpt = load_ckpt(path)
    net = ChessNet(**ckpt["hparams"])
    try:
        net.load_state_dict(ckpt["model"])
    except RuntimeError as e:
        raise RuntimeError(
            f"{path} boshqa (eski) tarmoq tuzilishida saqlangan, bu kod uni o'qiy olmaydi."
        ) from e
    net.eval()
    return net, ckpt

class TorchEvaluator:
    def __init__(self, net, device: str = "cpu", use_amp: bool = False, amp_dtype=None) -> None:
        import torch
        self.torch = torch
        self.net = net.to(device).eval()
        self.device = device
        self._torch_device = torch.device(device)
        self.use_amp = use_amp and device.startswith("cuda")
        self.amp_dtype = amp_dtype if amp_dtype is not None else torch.float16

    def ensure_device(self) -> None:
        if next(self.net.parameters()).device != self._torch_device:
            self.net = self.net.to(self.device)

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        if self.net.training:
            self.net.eval()
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
            if self.use_amp:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    logits, wdl, _ = self.net(t)
            else:
                logits, wdl, _ = self.net(t)
            logits = logits.float().cpu().numpy()
            wdl = wdl.float().cpu().numpy()
        return logits, wdl_to_value(wdl)

class OnnxEvaluator:
    def __init__(self, path: str, prefer_gpu: bool = True) -> None:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        providers = []
        if prefer_gpu:
            for ep in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
                if ep in avail:
                    providers.append(ep)
        providers.append("CPUExecutionProvider")
        self.sess = ort.InferenceSession(path, providers=providers)
        active = self.sess.get_providers()
        if prefer_gpu and active and active[0] == "CPUExecutionProvider":
            print(
                "[OnnxEvaluator] OGOHLANTIRISH: GPU provider topilmadi (CPU'da ishlayapti). "
                "GPU uchun: pip install onnxruntime-gpu"
            )

    def ensure_device(self) -> None:
        return None

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, wdl = self.sess.run(
            ["policy_logits", "wdl_logits"],
            {"x": np.ascontiguousarray(x, dtype=np.float32)},
        )
        return logits, wdl_to_value(wdl)
