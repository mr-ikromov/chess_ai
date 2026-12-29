from __future__ import annotations

import math
import torch
import torch.nn as nn
import chess_engine_rs as rs
import torch.nn.functional as F

NUM_SQUARES = 64
MLH_SCALE = float(rs.max_plies())

def mlh_encode(plies):
    x = plies / MLH_SCALE
    x = x.clamp(0.0, 1.0) if hasattr(x, "clamp") else x.clip(0.0, 1.0)
    return x ** 0.5

SQ_FEATURES = rs.sq_features()
GLOBAL_FEATURES = rs.global_features()
INPUT_SIZE = rs.input_size()
ACTION_SIZE = rs.action_size()

BASIS = 32
NO_MOVE = -1e4

class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.offset_bias = nn.Parameter(torch.zeros(n_heads, 15 * 15))
        self.squeeze = nn.Linear(d_model, 8)
        self.mix = nn.Linear(8 * NUM_SQUARES, n_heads * BASIS)
        self.resid_drop = nn.Dropout(dropout)

    def bias(self, x: torch.Tensor, offsets: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        weights = self.mix(F.gelu(self.squeeze(x).flatten(1))).view(B, self.h, BASIS)
        return (weights @ basis).view(B, self.h, T, T) + self.offset_bias[:, offsets]

    def forward(self, x: torch.Tensor, offsets: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if torch.compiler.is_exporting():
            bias = self.bias(x, offsets, basis)
            y = ((q @ k.transpose(-2, -1)) / math.sqrt(self.dh) + bias).softmax(-1) @ v
        else:
            with torch.autocast(device_type=x.device.type, enabled=False):
                bias = self.bias(x.float(), offsets, basis.float())
                bias = bias - bias.amax(-1, keepdim=True).detach()
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.dropout if self.training else 0.0)
        return self.resid_drop(self.proj(y.transpose(1, 2).reshape(B, T, D)))

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        hidden = max(16, d_model * 8 // 3 // 16 * 16)
        self.up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.up(x).chunk(2, dim=-1)
        return self.drop(self.down(self.drop(u * F.silu(gate))))

class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, dropout)

    def forward(self, x: torch.Tensor, offsets: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), offsets, basis)
        return x + self.mlp(self.norm2(x))

class PolicyHead(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.scale = 1.0 / math.sqrt(d_model)
        self.src = nn.Linear(d_model, d_model)
        self.dst = nn.Linear(d_model, d_model)
        self.under = nn.Linear(d_model, 3)
        pair = torch.zeros(ACTION_SIZE, dtype=torch.long)
        promo = torch.zeros(ACTION_SIZE, dtype=torch.long)
        exists = torch.zeros(ACTION_SIZE, dtype=torch.bool)
        for a, move in enumerate(rs.action_squares()):
            if move is not None:
                src, dst, under = move
                pair[a], exists[a] = src * NUM_SQUARES + dst, True
                if under:
                    promo[a] = 1 + (dst - 56) * 3 + under - 1
        self.register_buffer("pair", pair, persistent=False)
        self.register_buffer("promo", promo, persistent=False)
        self.register_buffer("missing", ~exists, persistent=False)

    def forward(self, sq: torch.Tensor) -> torch.Tensor:
        pairs = (self.src(sq) @ self.dst(sq).transpose(1, 2)) * self.scale
        under = F.pad(self.under(sq[:, 56:]).flatten(1), (1, 0))
        logits = pairs.flatten(1)[:, self.pair] + under[:, self.promo]
        return logits.masked_fill(self.missing, NO_MOVE)

class ChessNet(nn.Module):
    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, dropout: float = 0.0, av_head: bool = False,) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model ({d_model}) n_heads ({n_heads}) ga bo'linmaydi")
        self.hparams: dict = {"d_model": d_model, "n_layers": n_layers, "n_heads": n_heads, "dropout": dropout}
        if av_head:
            self.hparams["av_head"] = True
        self.square_proj = nn.Linear(SQ_FEATURES, d_model)
        self.glob_proj = nn.Linear(GLOBAL_FEATURES, d_model)
        self.square_emb = nn.Parameter(torch.randn(NUM_SQUARES, d_model) * 0.02)
        self.basis = nn.Parameter(torch.randn(BASIS, NUM_SQUARES * NUM_SQUARES) * 0.02)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, dropout) for _ in range(n_layers))
        self.norm = nn.RMSNorm(d_model)
        self.policy_head = PolicyHead(d_model)
        self.av_head = PolicyHead(d_model) if av_head else None
        self.pool = nn.Linear(d_model, 32)
        self.wdl_head = nn.Sequential(nn.Linear(32 * NUM_SQUARES, d_model), nn.GELU(), nn.Linear(d_model, 3))
        self.mlh_head = nn.Sequential(
            nn.Linear(32 * NUM_SQUARES, max(1, d_model // 2)), nn.GELU(),
            nn.Linear(max(1, d_model // 2), 1),
        )
        rank, file = torch.arange(NUM_SQUARES) // 8, torch.arange(NUM_SQUARES) % 8
        offsets = (rank[:, None] - rank + 7) * 15 + (file[:, None] - file + 7)
        self.register_buffer("offsets", offsets, persistent=False)
        self._init(n_layers)

    def _init(self, n_layers: int) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.mix.weight)
            for out in (blk.attn.proj, blk.mlp.down):
                nn.init.normal_(out.weight, std=0.02 / math.sqrt(2 * n_layers))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if self.av_head is not None and not any(k.startswith("av_head.") for k in state_dict):
            own = {k: v for k, v in self.state_dict().items() if k.startswith("av_head.")}
            state_dict = {**state_dict, **own}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x: torch.Tensor, with_av: bool = False):
        B = x.shape[0]
        sq = x[:, : NUM_SQUARES * SQ_FEATURES].reshape(B, NUM_SQUARES, SQ_FEATURES)
        g = x[:, NUM_SQUARES * SQ_FEATURES :]
        h = self.square_proj(sq) + self.glob_proj(g).unsqueeze(1) + self.square_emb
        for blk in self.blocks:
            h = blk(h, self.offsets, self.basis)
        h = self.norm(h)
        pooled = F.gelu(self.pool(h).flatten(1))
        mlh = torch.sigmoid(self.mlh_head(pooled)).squeeze(-1)
        if with_av:
            if self.av_head is None:
                raise ValueError("bu tarmoqda yurish bahosi boshi yo'q (av_head=False)")
            return self.policy_head(h), self.wdl_head(pooled), mlh, self.av_head(h)
        return self.policy_head(h), self.wdl_head(pooled), mlh

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

def export_onnx(model: ChessNet, path: str) -> None:
    import os
    import shutil
    import tempfile
    orig_device = next(model.parameters()).device
    orig_training = model.training
    model = model.cpu().eval()
    dummy = torch.zeros(2, INPUT_SIZE, dtype=torch.float32)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmpdir = tempfile.mkdtemp(dir=directory)
    base = os.path.basename(path)
    tmp = os.path.join(tmpdir, base)
    try:
        try:
            torch.onnx.export(
                model,
                (dummy,),
                tmp,
                input_names=["x"],
                output_names=["policy_logits", "wdl_logits", "moves_left"],
                dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8192)}},
                opset_version=18,
                dynamo=True,
            )
        except Exception as e:
            raise RuntimeError(
                f"ONNX eksport ishlamadi ({type(e).__name__}: {str(e)[:300]}). "
                f"Yechim: pip install -U onnx onnxscript."
            ) from e
        produced = os.listdir(tmpdir)
        for name in produced:
            target = os.path.join(directory, name)
            if os.path.isfile(target):
                os.remove(target)
        for name in produced:
            os.replace(os.path.join(tmpdir, name), os.path.join(directory, name))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        model.to(orig_device)
        model.train(orig_training)
