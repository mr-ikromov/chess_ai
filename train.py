from __future__ import annotations

import os
import json
import math
import time
import torch
import atexit
import random
import itertools
import checkpoint
import contextlib
import numpy as np
import chess_engine_rs as rs
from selfplay import SelfPlay
from safety import ThermalGuard
import torch.nn.functional as F
from evaluate import load_openings
from inference import TorchEvaluator
from actors import ActorInbox, publish_model
from concurrent.futures import ThreadPoolExecutor
from config import parse_args, validate_args, resolve_precision
from network import INPUT_SIZE, ChessNet, export_onnx, mlh_encode
from checkpoint import SaveGuard, find_resume, load_ckpt, save_ckpt, warn_low_disk
from schedules import (
    blend_at,
    lr_at,
    progress_at,
    selfplay_window,
    stage_at,
    teacher_share_at,
    temp_endgame_at,
)

SOURCE_TEACHER = 1
SOURCE_AV = 4

MIRROR_PROB = 0.5
LAST_AV_LOSS = [float("nan")]
HIDE_HISTORY_PROB = 0.1

def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with contextlib.suppress(Exception):
            torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

class EMA:
    def __init__(self, model: torch.nn.Module, decay: float | None = None) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int = 0) -> None:
        d = 0.5 ** (1.0 / max(1.0, 0.02 * step)) if self.decay is None else self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if torch.is_floating_point(v):
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                s.copy_(v)

    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def state(self) -> dict:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load(self, st: dict) -> None:
        for k in self.shadow:
            if k in st:
                self.shadow[k].copy_(st[k].to(self.shadow[k].device))

class Logger:
    def __init__(self, log_dir: str | None) -> None:
        self.writer = None
        if not log_dir or log_dir == "none":
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
            print(f"TensorBoard: {log_dir}")
        except Exception as e:
            print(f"TensorBoard yo'q ({e}) — logging o'tkazib yuborildi.")

    def scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()

def maybe_compile(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    if not enabled:
        return model
    try:
        compiled = torch.compile(model)
        print("torch.compile: yoqildi")
        return compiled
    except Exception as e:
        print(f"torch.compile ishlamadi ({e}) — oddiy model ishlatiladi")
        return model

def autotune_parallel(
    net: torch.nn.Module,
    device: str,
    use_amp: bool,
    amp_dtype: torch.dtype,
    leaves_per_game: int,
    max_batch: int | None = None,
) -> tuple[int, int, float]:
    cuda = device.startswith("cuda")
    cap = max_batch or (4096 if cuda else 512)
    was_training = net.training
    net.eval()
    speed: dict[int, float] = {}
    b = 16
    with torch.no_grad():
        while b <= cap:
            try:
                x = torch.randn(b, INPUT_SIZE, device=device)
                times = []
                for _ in range(4):
                    t0 = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp and cuda):
                        logits, wdl, _ = net(x)
                    logits.float().cpu(), wdl.float().cpu()
                    times.append(time.perf_counter() - t0)
                speed[b] = b / min(times[1:])
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                break
            finally:
                if cuda:
                    torch.cuda.empty_cache()
            b *= 2
    net.train(was_training)
    if not speed:
        raise RuntimeError("avto-parallel: 16 ta pozitsiya ham sig'madi, VRAM yetarli emas.")
    peak = max(speed.values())
    batch = min(k for k, v in speed.items() if v >= 0.9 * peak)
    return max(1, batch // max(1, leaves_per_game)), batch, speed[batch]

def setup_ddp() -> tuple[int, int, int, str, bool]:
    if "RANK" not in os.environ:
        return 0, 1, 0, ("cuda" if torch.cuda.is_available() else "cpu"), False
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        if local_rank >= n_gpu:
            raise SystemExit(
                f"LOCAL_RANK={local_rank} lekin faqat {n_gpu} ta GPU bor. "
                f"--nproc_per_node GPU sonidan oshmasligi kerak "
                f"(masalan: torchrun --nproc_per_node={n_gpu} train.py ...)."
            )
    torch.distributed.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank, device, True

def cleanup_ddp() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim > 1 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

def autotune_batch(
    raw_net: torch.nn.Module,
    device: str,
    start_bs: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    lr: float,
    weight_decay: float,
) -> int:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return start_bs
    snapshot = {k: v.detach().clone() for k, v in raw_net.state_dict().items()}
    bs = start_bs
    chosen = 0
    while bs >= 16:
        opt = torch.optim.AdamW(param_groups(raw_net, weight_decay), lr=lr)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        try:
            x = torch.randn(bs, INPUT_SIZE, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits, wdl, _ = raw_net(x)
                loss = logits.float().mean() + wdl.float().mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            del x, logits, wdl, loss, opt, scaler
            torch.cuda.empty_cache()
            chosen = bs
            break
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            import gc
            with contextlib.suppress(Exception):
                opt.zero_grad(set_to_none=True)
            del opt, scaler
            gc.collect()
            torch.cuda.empty_cache()
            bs //= 2
    raw_net.load_state_dict(snapshot)
    torch.cuda.empty_cache()
    if chosen == 0:
        raise RuntimeError(
            "auto-batch: bs=16 ham OOM berdi — VRAM yetarli emas. "
            "Yechim: kichikroq --n-layers/--d-model, kichikroq --batch-size yoki kattaroq GPU."
        )
    if chosen != start_bs:
        print(f"[auto-batch] VRAM cheklovi -> batch-size {chosen}")
    return chosen

class ReplayRatio:
    def __init__(self, ratio: float, owed: float = 0.0) -> None:
        self.ratio = ratio
        self.owed = owed

    def add(self, new_positions: float) -> None:
        self.owed += self.ratio * new_positions

    def take(self, per_step: int) -> int:
        steps = int(self.owed // per_step)
        self.owed -= steps * per_step
        return steps

class _ResignCalibrator:
    FLOOR = -0.99

    def __init__(self, start: float, target: float, window: int = 30, step: float = 0.02) -> None:
        self.ceiling = start
        self.target = target
        self.window = max(1, window)
        self.step = step
        self.checked = 0
        self.false_positives = 0

    def update(self, threshold: float, checked: int, false_positives: int):
        self.checked += max(0, checked)
        self.false_positives += max(0, false_positives)
        if self.checked < self.window:
            return threshold, None
        fp = self.false_positives / self.checked
        n, k = self.checked, self.false_positives
        self.checked = 0
        self.false_positives = 0
        if fp > self.target and threshold > self.FLOOR:
            new = max(self.FLOOR, round(threshold - self.step, 4))
            return new, (f"noto'g'ri taslim {fp:.1%} > {self.target:.0%} " f"({k}/{n}) — chegara {threshold:.2f} -> {new:.2f}")
        if fp < self.target / 2 and threshold < self.ceiling:
            new = min(self.ceiling, round(threshold + self.step, 4))
            return new, (f"noto'g'ri taslim {fp:.1%} < {self.target / 2:.1%} " f"({k}/{n}) — chegara {threshold:.2f} -> {new:.2f}")
        return threshold, None

def load_replay(replay: rs.Replay, data_dir: str, rank: int = 0, world: int = 1) -> None:
    loaded, corrupt, foreign = replay.load(data_dir, rank, world)
    for msg in corrupt:
        print(f"OGOHLANTIRISH: pozitsiya fayli buzuq, .buzuq deb nomlandi: {msg}")
    for msg in foreign:
        print(f"OGOHLANTIRISH: pozitsiya fayli o'qilmadi, joyida qoldi: {msg}")
    text = ", ".join(f"{name} {n:,}" for name, n in loaded if n)
    print(f"Pozitsiyalar yuklandi: {text}" if text else "Pozitsiyalar: hali yo'q")

def lessons_ready(path: str, need_count: bool) -> bool:
    if not os.path.isdir(os.path.join(path, "valid")):
        return False
    manifest = os.path.join(path, "soni.json")
    if not os.path.exists(manifest):
        return not need_count
    with open(manifest, encoding="utf-8") as f:
        want = json.load(f)["fayllar"]
    return sum(name.endswith(".chunk") for name in os.listdir(path)) >= want

def load_chessbench(replay: rs.Replay, files: list[str], cap: int, rank: int = 0, world: int = 1) -> None:
    t0, got, bad = time.time(), 0, 0
    for i, path in enumerate(files):
        if i % max(world, 1) != rank or got >= cap:
            continue
        n, b = replay.push_chessbench(path, cap - got)
        got, bad = got + n, bad + b
    if got == 0:
        raise SystemExit(f"ChessBench fayllaridan hech narsa o'qilmadi: {files}")
    print(f"ChessBench: {got:,} yozuv ({bad:,} yaroqsiz), {len(files)} fayl, " f"{time.time() - t0:.0f}s")

def _wdl_soft_target(z: torch.Tensor, q: torch.Tensor, blend: float | torch.Tensor, smoothing: float) -> torch.Tensor:
    onehot = F.one_hot(z, num_classes=3).float()
    qc = q.clamp(-1.0, 1.0)
    win = qc.clamp(min=0.0)
    loss = (-qc).clamp(min=0.0)
    draw = (1.0 - win - loss).clamp(min=0.0)
    qdist = torch.stack([win, draw, loss], dim=1)
    if isinstance(blend, torch.Tensor):
        blend = blend.unsqueeze(1)
    target = blend * onehot + (1.0 - blend) * qdist
    if smoothing > 0.0:
        target = target * (1.0 - smoothing) + smoothing / 3.0
    return target

def batch_counts(args, replay: rs.Replay, teacher_share: float = 0.0) -> dict[str, int]:
    n_tb = tablebase_share(args, replay)
    n_av = round(args.batch_size * args.av_frac) if replay.size("av") else 0
    rest = args.batch_size - n_tb - n_av
    n_teacher = round(rest * teacher_share) if replay.size("teacher") else 0
    return {"selfplay": rest - n_teacher, "teacher": n_teacher, "tablebase": n_tb, "av": n_av}

@torch.no_grad()
def validate(net, valid: rs.Replay, device: str, use_amp: bool, amp_dtype, batches: int = 20) -> dict[str, float]:
    was_training = net.training
    net.eval()
    total = dict.fromkeys(("policy", "wdl", "yurish", "baho"), 0.0)
    for i in range(batches):
        b = valid.batch(i, teacher=1024)
        x, pi, legal, z, q = (torch.from_numpy(b[k]).to(device) for k in ("x", "pi", "legal", "z", "q"))
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            logits, wdl, _ = net(x)
        if use_amp and not (torch.isfinite(logits).all() and torch.isfinite(wdl).all()):
            logits, wdl, _ = net(x)
        logits = logits.float().masked_fill(legal == 0, -1e9)
        logp, wdl_logp = F.log_softmax(logits, 1), F.log_softmax(wdl.float(), 1)
        p = wdl_logp.exp()
        total["policy"] -= (pi * logp).sum(1).mean().item()
        total["wdl"] -= (_wdl_soft_target(z, q, 0.0, 0.0) * wdl_logp).sum(1).mean().item()
        total["yurish"] += (logits.argmax(1) == pi.argmax(1)).float().mean().item()
        total["baho"] += (p[:, 0] - p[:, 2] - q).abs().mean().item()
    net.train(was_training)
    return {k: v / batches for k, v in total.items()}

def tablebase_share(args, replay: rs.Replay) -> int:
    lessons = replay.size("tablebase")
    frac = min(args.tb_distill_frac, lessons / max(lessons + replay.size(), 1))
    return min(int(args.batch_size * frac), args.batch_size - 1)

def prefetch(make, n: int):
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(make) if n else None
        for i in range(n):
            ready = pending.result()
            if i + 1 < n:
                pending = pool.submit(make)
            yield ready

def train_phase(model, raw_net, optimizer, scaler, replay, args, rng, guard, global_step, progress, device, ema, logger=None, *, steps, value_blend=None, teacher_share=0.0):
    model.train()
    use_amp, amp_dtype = resolve_precision(args.precision, device)
    use_scaler = use_amp and amp_dtype == torch.float16
    accum = max(1, args.accum_steps)
    last = (0.0, 0.0, 0.0, 0.0, 0.0)
    opt_step_count = 0
    micro = 0
    nonfinite = 0
    fp32_retry = 0
    oom = 0
    counts = batch_counts(args, replay, teacher_share)
    def next_batch():
        return replay.batch(int(rng.integers(2**63)), **counts, mirror=MIRROR_PROB, hide_history=HIDE_HISTORY_PROB)
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(prefetch(next_batch, steps)):
        lr = lr_at(global_step, progress, args.lr, args.warmup_steps, args.lr_min)
        for g in optimizer.param_groups:
            g["lr"] = lr
        x, pi, legal, z, q, plies_left, source = (
            torch.from_numpy(batch[k]).to(device, non_blocking=True)
            for k in ("x", "pi", "legal", "z", "q", "plies_left", "source")
        )
        is_av = source == SOURCE_AV
        has_av = counts["av"] > 0
        av_action = pi.argmax(dim=1)
        av_target = ((q + 1.0) * 0.5).clamp(0.0, 1.0)
        keep = (~is_av).float()
        n_keep = keep.sum().clamp(min=1.0)
        if args.label_smoothing > 0.0:
            n_legal = legal.sum(dim=1, keepdim=True).clamp(min=1.0)
            pi = pi * (1.0 - args.label_smoothing) + args.label_smoothing * legal / n_legal
        blend = torch.full_like(q, args.value_blend if value_blend is None else value_blend)
        blend[source == SOURCE_TEACHER] = 0.0
        wdl_target = _wdl_soft_target(z, q, blend, args.wdl_smoothing)
        mlh_known = (plies_left > 0).float()
        mlh_target = mlh_encode(plies_left)
        def losses(amp):
            av_loss = None
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
                if has_av:
                    logits, wdl, mlh, av = model(x, with_av=True)
                else:
                    logits, wdl, mlh = model(x)
                logp = F.log_softmax(logits, dim=1)
                policy_ps = -(pi * logp).sum(dim=1)
                wdl_logp = F.log_softmax(wdl, dim=1)
                wdl_ps = -(wdl_target * wdl_logp).sum(dim=1)
                mlh_ps = F.smooth_l1_loss(mlh.float(), mlh_target, reduction="none")
                mlh_ps = mlh_ps * mlh_known * keep
                policy_loss = (policy_ps * keep).sum() / n_keep
                wdl_loss = (wdl_ps * keep).sum() / n_keep
                mlh_loss = mlh_ps.sum() / (mlh_known * keep).sum().clamp(min=1.0)
                loss = (
                    args.policy_weight * policy_loss
                    + args.value_weight * wdl_loss
                    + args.mlh_weight * mlh_loss
                )
                if has_av:
                    av_logit = av.float().gather(1, av_action[:, None]).squeeze(1)
                    av_ps = F.binary_cross_entropy_with_logits(av_logit, av_target, reduction="none")
                    av_loss = (av_ps * is_av.float()).sum() / is_av.float().sum().clamp(min=1.0)
                    loss = loss + args.av_weight * av_loss
            return loss, logits, wdl, policy_loss, wdl_loss, mlh_loss, av_loss
        try:
            out = losses(use_amp)
            if use_amp and not torch.isfinite(out[0]):
                out = None
                fp32_retry += 1
                if fp32_retry <= 3 or fp32_retry % 50 == 0:
                    print(f"\n        [OGOHLANTIRISH] {amp_dtype} da loss chekli emas — "
                          f"qadam {step} fp32 da qayta hisoblandi (jami {fp32_retry}).")
                out = losses(False)
            loss, logits, wdl, policy_loss, wdl_loss, mlh_loss, av_loss = out
            if not torch.isfinite(loss):
                bad_loss = loss.item()
                out = loss = logits = wdl = policy_loss = wdl_loss = mlh_loss = av_loss = None
                nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                if nonfinite <= 3 or nonfinite % 50 == 0:
                    print(f"\n        [OGOHLANTIRISH] loss chekli emas ({bad_loss}) — "
                          f"qadam {step} o'tkazib yuborildi (jami {nonfinite}).")
                if nonfinite > max(10, steps // 2):
                    raise RuntimeError(
                        f"Loss {nonfinite} marta chekli bo'lmadi — trening beqaror. "
                        f"Yechim: --lr ni pasaytiring, --precision bf16 yoki --precision fp32."
                    )
                continue
            if use_scaler:
                scaler.scale(loss / accum).backward()
            else:
                (loss / accum).backward()
            micro += 1
            if micro % accum == 0 or step + 1 == steps:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_net.parameters(), args.grad_clip)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step_count += 1
                if opt_step_count % 50 == 1 and not all(torch.isfinite(p).all() for p in raw_net.parameters()):
                    raise RuntimeError(
                        "Model og'irliklari NaN/Inf bo'lib qoldi — trening to'xtatildi. "
                        "Oxirgi sog'lom checkpoint `latest.pt` da. "
                        "Yechim: --lr ni pasaytiring yoki --precision bf16."
                    )
                if ema is not None:
                    ema.update(raw_net, global_step)
        except torch.OutOfMemoryError:
            out = loss = logits = wdl = policy_loss = wdl_loss = mlh_loss = av_loss = None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            micro = 0
            oom += 1
            if oom <= 3 or oom % 50 == 0:
                print(
                    f"        [OGOHLANTIRISH] OOM step {step} — o'tkazib yuborildi "
                    f"(jami {oom}). Tez-tez bo'lsa --batch-size ni kamaytiring."
                )
            if oom > max(10, steps // 2):
                raise RuntimeError(
                    f"Trening qadami {oom} marta OOM berdi — VRAM yetarli emas. "
                    f"Yechim: --batch-size ni kamaytiring yoki --auto-batch qo'shing."
                ) from None
            continue
        with torch.no_grad():
            masked = logits.masked_fill(legal == 0, float("-inf"))
            kb = keep.bool()
            move_acc = (masked.argmax(1) == pi.argmax(1))[kb].float().mean().item()
            wdl_acc = (wdl.argmax(1) == z)[kb].float().mean().item()
            if has_av:
                LAST_AV_LOSS[0] = av_loss.item()
        last = (policy_loss.item(), wdl_loss.item(), move_acc, wdl_acc,
                mlh_loss.item())
        global_step += 1
        if logger is not None:
            logger.scalar("loss/policy", last[0], global_step)
            logger.scalar("loss/wdl", last[1], global_step)
            logger.scalar("acc/move", last[2], global_step)
            logger.scalar("acc/wdl", last[3], global_step)
            logger.scalar("loss/mlh", last[4], global_step)
            logger.scalar("lr", lr, global_step)
            if has_av:
                logger.scalar("loss/av", LAST_AV_LOSS[0], global_step)
        if (step + 1) % 20 == 0 or step + 1 == steps:
            print(
                f"\r        trening {step + 1}/{steps} "
                f"({100 * (step + 1) // steps}%): lr={lr:.2e} "
                f"policy={last[0]:.3f} wdl={last[1]:.3f} mlh={last[4]:.4f} "
                f"yurish={last[2] * 100:.1f}% natija={last[3] * 100:.1f}%"
                + (f" av={LAST_AV_LOSS[0]:.4f}" if has_av else ""),
                end="", flush=True,
            )
        if guard:
            guard.periodic_check()
    print()
    if nonfinite > 0 and opt_step_count == 0 and steps > 0:
        raise RuntimeError(
            f"Trening fazasidagi {steps} qadamning hammasi chekli bo'lmagan "
            f"loss berdi — model buzilgan. Oxirgi sog'lom checkpoint saqlanib qolgan. "
            f"Yechim: --lr ni pasaytiring, --precision bf16 yoki --precision fp32."
        )
    return (*last, global_step)

def load_start_fens(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8") as f:
            fens = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    except OSError as e:
        raise SystemExit(f"--start-fens {path} o'qilmadi: {e}") from e
    if not fens:
        raise SystemExit(f"--start-fens {path} bo'sh")
    return fens

def main() -> None:
    args = parse_args()
    checkpoint.ALLOW_UNSAFE = args.allow_unsafe_ckpt
    rank, world_size, local_rank, ddp_device, is_ddp = setup_ddp()
    device = ddp_device if is_ddp else args.device
    is_main = rank == 0
    if args.actor_dir and is_ddp:
        raise SystemExit("--actor-dir bitta o'quvchi jarayon bilan ishlaydi (DDP'siz): o'yinlarni " "aktyorlar o'ynaydi, ko'p GPU'ni aktyorlarga bering.")
    validate_args(args, is_main)
    set_seed(args.seed + rank, args.deterministic)
    if is_main:
        os.makedirs(args.ckpt_dir, exist_ok=True)
    if is_ddp:
        torch.distributed.barrier()
    print(f"[Rank {rank}/{world_size}] Qurilma: {device}")
    if device.startswith("cuda") and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"[Rank {rank}] GPU: {torch.cuda.get_device_name(local_rank)} | "
              f"VRAM {total / 1e9:.1f}GB (bo'sh {free / 1e9:.1f}GB)")
    if args.tablebase and not os.path.exists(args.tablebase):
        print(f"OGOHLANTIRISH: tablebase fayli yo'q: {args.tablebase}")
        args.tablebase = None
    openings = load_openings()
    start_fens = load_start_fens(args.start_fens) if args.start_fens else None
    save_guard = SaveGuard()
    resign_cal = _ResignCalibrator(args.resign_threshold, args.resign_fp_target, args.resign_fp_window)
    tb_teacher = None
    if args.tb_distill_frac > 0.0 and not args.tablebase and is_main:
        print(f"OGOHLANTIRISH: --tb-distill-frac {args.tb_distill_frac:.0%} berilgan, " f"lekin --tablebase yo'q — distillyatsiya bajarilmaydi.")
    if args.tablebase:
        try:
            tb_teacher = rs.Tablebase.load(args.tablebase)
        except OSError as e:
            raise SystemExit(f"--tablebase {args.tablebase} o'qilmadi: {e}\n" f"  Yechim: faylni qaytadan yarating.") from e
    latest = os.path.join(args.ckpt_dir, "latest.pt")
    best = os.path.join(args.ckpt_dir, "best.pt")
    best_onnx = os.path.join(args.ckpt_dir, "best.onnx")
    data_dir = os.path.join(args.ckpt_dir, "data")
    if is_ddp and not is_main:
        torch.distributed.barrier()
    resume = find_resume(args.ckpt_dir, quarantine=is_main)
    if is_ddp and is_main:
        torch.distributed.barrier()
    peeked, resume_path = resume if resume else (None, None)
    if peeked is not None:
        hp = peeked["hparams"]
        cur = {"d_model": args.d_model, "n_layers": args.n_layers, "n_heads": args.n_heads}
        ckp = {k: hp[k] for k in cur if k in hp}
        if ckp != cur and is_main:
            print(f"OGOHLANTIRISH: checkpoint hparams {ckp} != args {cur}. " f"Checkpoint hparams ishlatiladi (resume mosligi uchun).")
        for k, v in ckp.items():
            setattr(args, k, v)
    init_ck = None
    if args.init and peeked is not None:
        if is_main:
            print(f"--init e'tiborga olinmadi: {os.path.basename(resume_path)} dan davom etiladi.")
    elif args.init:
        try:
            init_ck = load_ckpt(args.init)
        except Exception as e:
            raise SystemExit(f"--init {args.init} o'qilmadi: {str(e).splitlines()[0][:200]}") from e
        for k in ("d_model", "n_layers", "n_heads"):
            setattr(args, k, init_ck["hparams"][k])
    av_head = args.av_frac > 0.0 or bool(peeked is not None and peeked["hparams"].get("av_head"))
    raw_net = ChessNet(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout, av_head=av_head,).to(device)
    if init_ck is not None:
        raw_net.load_state_dict(init_ck["model"])
        if is_main:
            print(f"Boshlang'ich og'irliklar: {args.init}")
        del init_ck
    use_amp, amp_dtype = resolve_precision(args.precision, device)
    if is_main:
        print(f"Model: {args.n_layers} qatlam, d_model {args.d_model}, {args.n_heads} bosh | " f"aniqlik {args.precision} -> {str(amp_dtype).removeprefix('torch.') if use_amp else 'float32'} | {device}")
    if args.parallel == 0:
        args.parallel, wave, speed = autotune_parallel(raw_net, device, use_amp, amp_dtype, args.leaves_per_wave)
        print(f"[Rank {rank}] Avtomatik --parallel {args.parallel} " f"(partiya {wave}, {speed:,.0f} baho/s)")
    if args.auto_batch:
        args.batch_size = autotune_batch(raw_net, device, args.batch_size, use_amp, amp_dtype, args.lr, args.weight_decay)
    net = raw_net
    if is_ddp:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank] if device.startswith("cuda") else None)
        print(f"[Rank {rank}] DDP yoqildi (world_size={world_size})")
    net = maybe_compile(net, (not args.no_compile) and device.startswith("cuda"))
    optimizer = torch.optim.AdamW(param_groups(raw_net, args.weight_decay), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    guard = ThermalGuard(gpu_max=args.gpu_max_temp, gpu_resume=args.gpu_resume_temp)
    ema = None if args.ema_decay == 0 else EMA(raw_net, args.ema_decay)
    replay = rs.Replay(args.buffer_size, teacher=args.teacher_positions, tablebase=args.tb_distill_pool, av=args.av_positions if args.av_frac > 0.0 else 0)
    if args.av_frac > 0.0:
        load_chessbench(replay, args.av_files, args.av_positions, rank, world_size)
    ratio = ReplayRatio(args.replay_ratio)
    rng = np.random.default_rng(args.seed + rank)
    logdir = None if args.log_dir == "none" else (args.log_dir or os.path.join(args.ckpt_dir, "logs"))
    logger = Logger(logdir if is_main else None)
    start_iter, global_step, hours_before = 0, 0, 0.0
    selfplay_total = None
    if peeked is not None:
        try:
            raw_net.load_state_dict(peeked["model"])
        except RuntimeError as e:
            raise SystemExit(
                f"'{os.path.basename(resume_path)}' checkpointi joriy model arxitekturasiga "
                f"mos kelmadi.\n  Sabab: {str(e).splitlines()[-1].strip()[:200]}\n"
                f"  Yechim: boshqa --ckpt-dir bering."
            ) from e
        if peeked.get("opt"):
            optimizer.load_state_dict(peeked["opt"])
            for st in optimizer.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        st[k] = v.to(device)
        if ema is not None and peeked.get("ema"):
            ema.load(peeked["ema"])
        sc_state = peeked.get("scaler")
        if sc_state is not None and scaler.is_enabled():
            scaler.load_state_dict(sc_state)
        meta = peeked.get("meta", {})
        start_iter = meta.get("iter", 0)
        global_step = meta.get("global_step", 0)
        hours_before = meta.get("hours", 0.0)
        ratio.owed = meta.get("replay_owed", 0.0)
        selfplay_total = meta.get("selfplay_total")
        saved_rt = meta.get("resign_threshold")
        if saved_rt is not None and saved_rt < args.resign_threshold:
            print(f"Kalibrlangan resign-threshold tiklandi: " f"{args.resign_threshold:.2f} -> {saved_rt:.2f}")
            args.resign_threshold = max(saved_rt, _ResignCalibrator.FLOOR)
        print(f"Resume: {resume_path} (iteratsiya {start_iter}, " f"{hours_before:.2f}/{args.hours:g} soat)")
        peeked = None
    elif is_main:
        save_ckpt(best, raw_net, optimizer, {"iter": 0}, ema, scaler)
        if args.export_onnx:
            try:
                export_onnx(raw_net, best_onnx)
            except Exception as e:
                print(f"OGOHLANTIRISH: ONNX eksport ishlamadi ({e}); trening davom etadi.")
    if is_ddp:
        torch.distributed.barrier()
    stages = args.teacher_stages
    stage_ends = [end for _, end in stages]
    stage = None
    warned_stages: set[int] = set()
    def use_stage(i: int) -> bool:
        nonlocal stage
        path = stages[i][0]
        if not lessons_ready(path, need_count=bool(args.teacher_plan)):
            return False
        if stage is not None:
            replay.set_capacity("teacher", 0)
            replay.set_capacity("teacher", args.teacher_positions)
        load_replay(replay, path, rank, world_size)
        stage = i
        return True
    if stages:
        want = stage_at(stage_ends, hours_before)
        if not any(use_stage(i) for i in range(want, -1, -1)):
            raise SystemExit(f"Darslik qismlaridan birortasi ham topilmadi: {stages[0][0]}")
        if is_main and len(stages) > 1:
            plan = ", ".join(f"{os.path.basename(p)} {end:g} soatgacha" for p, end in stages)
            print(f"Darslik rejasi: {plan}")
    load_replay(replay, data_dir, rank, world_size)
    if selfplay_total is None:
        selfplay_total = replay.size() * world_size
    def fit_window() -> None:
        cap = selfplay_window(int(selfplay_total), args.buffer_size * world_size, args.min_buffer * world_size)
        replay.set_capacity("selfplay", cap // world_size)
    fit_window()
    missing = args.tb_distill_pool - replay.size("tablebase")
    if tb_teacher is not None and args.tb_distill_frac > 0.0 and missing > 0:
        win, draw, loss = replay.push_tablebase(tb_teacher, missing, 4, args.seed + rank)
        print(f"[tb-distill] {win + draw + loss:,} pozitsiya | yutuq {win:,} durang {draw:,} "
              f"mag'lubiyat {loss:,} | har partiyada {args.tb_distill_frac:.0%}")
    has_teacher = replay.size("teacher") > 0 and (args.teacher_frac > 0.0 or args.teacher_mix > 0.0)
    if is_ddp:
        t = torch.tensor([float(has_teacher)], device=device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
        has_teacher = t.item() > 0.5
    valid = rs.Replay(1, teacher=20_000)
    valid.load(os.path.join(stages[stage][0] if stages else data_dir, "valid"))
    if is_main and not has_teacher:
        print("Ustoz darslari yo'q: model noldan, self-play bilan o'rganadi " "(ustoz uchun avval teacher.py).")
    print(f"Model parametrlari: {raw_net.num_params():,} | batch-size {args.batch_size}" f"{f' x {args.accum_steps} accum' if args.accum_steps > 1 else ''}")
    cand_net = ChessNet(**raw_net.hparams).to(device)
    eval_cand = TorchEvaluator(cand_net, device, use_amp=use_amp, amp_dtype=amp_dtype)
    eval_new = TorchEvaluator(raw_net, device, use_amp=use_amp, amp_dtype=amp_dtype)
    def save_data() -> None:
        warn_low_disk(args.ckpt_dir, 500)
        replay.save(data_dir, rank, int(args.data_disk_gb * 1e9 / world_size))
    def _cleanup() -> None:
        try:
            save_data()
        except Exception as e:
            print(f"[OGOHLANTIRISH] pozitsiyalar saqlanmadi: {e}")
        logger.close()
        cleanup_ddp()
    atexit.register(_cleanup)
    t_start = time.time()
    def hours_now() -> float:
        return hours_before + (time.time() - t_start) / 3600
    def candidate() -> None:
        if ema is not None:
            ema.copy_to(cand_net)
        else:
            cand_net.load_state_dict(raw_net.state_dict())
        eval_cand.ensure_device()
    def save_best(it: int) -> None:
        save_guard("best.pt", save_ckpt, best, cand_net, optimizer, {"iter": it + 1, "global_step": global_step, "hours": hours_now()}, ema, scaler)
        if args.export_onnx:
            try:
                export_onnx(cand_net, best_onnx)
            except Exception as e:
                print(f"        [OGOHLANTIRISH] ONNX eksport ishlamadi ({e}); "
                      f"trening davom etadi, best.pt saqlangan.")
            for ev in (eval_new, eval_cand):
                ev.ensure_device()
    def save_latest(it: int) -> None:
        save_guard("latest.pt", save_ckpt, latest, raw_net, optimizer,
        {"iter": it + 1, "global_step": global_step,
        "hours": hours_now(), "resign_threshold": args.resign_threshold,
        "replay_owed": ratio.owed, "selfplay_total": selfplay_total},
        ema, scaler, keep_prev=True)
    def teacher_report(it: int, t0: float, losses: list[float]) -> float:
        seen = args.teacher_steps * args.accum_steps * args.batch_size * world_size
        speed = seen / (time.time() - t0)
        text, score = "", losses[0] + losses[1]
        if valid.size("teacher"):
            v = validate(cand_net, valid, device, use_amp, amp_dtype)
            score = v["policy"] + v["wdl"]
            text = (f"sinov_policy={v['policy']:.4f} sinov_wdl={v['wdl']:.4f} " f"sinov_yurish={v['yurish']:.3f} sinov_baho={v['baho']:.3f} ")
            for k, value in v.items():
                logger.scalar(f"valid/{k}", value, it)
        av = f"loss_av={LAST_AV_LOSS[0]:.4f} " if args.av_frac > 0.0 else ""
        print(f"[USTOZ] iter={it + 1} {text}loss_policy={losses[0]:.4f} loss_wdl={losses[1]:.4f} "
              f"{av}steps={global_step} poz_s={speed:.0f} "
              f"elapsed_h={hours_now():.2f}")
        return score
    best_score = math.inf
    if resume_path and os.path.exists(best):
        try:
            best_ck = load_ckpt(best)
        except Exception as e:
            best_ck = None
            if is_main:
                os.replace(best, best + ".buzuq")
                print(f"OGOHLANTIRISH: best.pt o'qilmadi ({str(e).splitlines()[0][:120]}). U " f"best.pt.buzuq deb saqlab qo'yildi, keyingi nomzod best.pt bo'ladi.")
        if best_ck is not None:
            best_hp = best_ck.get("hparams", {})
            if any(best_hp.get(k) != raw_net.hparams[k] for k in ("d_model", "n_layers", "n_heads")):
                raise SystemExit(
                    f"'best.pt' arxitekturasi {best_hp} joriy model {raw_net.hparams} dan farq "
                    f"qiladi, uning ustidan yozilmaydi.\n"
                    f"Yechim: {args.ckpt_dir} dagi best.pt ni boshqa joyga oling yoki "
                    f"boshqa --ckpt-dir tanlang.")
            if (is_main and has_teacher and valid.size("teacher")
                    and best_ck.get("meta", {}).get("iter", 0) > 0):
                cand_net.load_state_dict(best_ck["model"], strict=False)
                v = validate(cand_net, valid, device, use_amp, amp_dtype)
                best_score = v["policy"] + v["wdl"]
            del best_ck
    def selfplay_config(sims: int, temp_endgame: float) -> dict:
        return {
            "n_parallel": args.parallel, "sims": sims, "c_puct": args.c_puct, "fpu": args.fpu,
            "dirichlet_alpha": args.dirichlet_alpha, "dirichlet_eps": args.dirichlet_eps,
            "temp_moves": args.temp_moves, "temp_linear": (args.temp_schedule == "linear"),
            "temp_endgame": temp_endgame, "leaves_per_wave": args.leaves_per_wave,
            "fast_sims": args.fast_sims, "full_search_prob": args.full_search_prob,
            "forced_playout_k": args.forced_playout_k, "resign_threshold": args.resign_threshold,
            "resign_playthrough": args.resign_playthrough,
        }
    def new_selfplay(it: int) -> SelfPlay:
        return SelfPlay(
            eval_new, **selfplay_config(args.sims, args.temp_endgame),
            openings=openings,
            start_fens=start_fens,
            seed=args.seed + it + rank * 10000,
            tablebase=tb_teacher,
            continuous=True,
            streams=args.sp_streams or (2 if device.startswith("cuda") else 1),
        )
    inbox = ActorInbox(args.actor_dir) if args.actor_dir else None
    sp = None
    for it in itertools.count(start_iter):
        elapsed_h = (time.time() - t_start) / 3600
        progress = progress_at(hours_now(), args.hours, it, args.iterations)
        stop = 0
        if progress >= 1.0:
            stop = 1
        elif args.session_hours is not None and elapsed_h >= args.session_hours:
            stop = 2
        if is_ddp:
            t = torch.tensor([float(stop), progress], device=device)
            torch.distributed.broadcast(t, 0)
            stop, progress = int(t[0].item()), t[1].item()
        if stop:
            if is_main and stop == 1:
                print(f"\nTrening budjeti tugadi ({hours_now():.2f}/{args.hours:g} soat, " f"{it} iteratsiya).")
            elif is_main:
                print(f"\nSessiya vaqti tugadi ({args.session_hours:g} soat). Shu buyruq bilan " f"davom ettiring: {hours_now():.2f}/{args.hours:g} soat bajarildi.")
            break
        if stages and (want := stage_at(stage_ends, hours_now())) != stage:
            name = os.path.basename(stages[want][0])
            if use_stage(want):
                if is_main:
                    print(f"\n=== Darslik almashdi: {name}, {replay.size('teacher'):,} dars " f"({hours_now():.2f} soatda) ===")
            elif is_main and want not in warned_stages:
                warned_stages.add(want)
                print(f"OGOHLANTIRISH: {name} hali to'liq emas (valid/ yoki soni.json dagi bo'laklar yo'q); "
                f"{os.path.basename(stages[stage][0])} bilan davom etiladi, keyingi "
                f"iteratsiyalarda qayta tekshiriladi.")
        teacher_share = (teacher_share_at(progress, args.teacher_frac, args.teacher_mix) if has_teacher else 0.0)
        if teacher_share == 1.0:
            t0 = time.time()
            if is_main:
                print(f"\n=== Iteratsiya {it + 1} | {progress:.1%} | {hours_now():.2f}/{args.hours:g} "
                f"soat | ustozdan o'rganish, {replay.size('teacher'):,} dars ===")
            guard.wait_if_hot()
            if tb_teacher is not None and args.tb_distill_frac > 0.0 and it > start_iter:
                replay.push_tablebase(tb_teacher, args.tb_distill_pool, 4, args.seed + rank + 1000 * (it + 1))
            *losses, global_step = train_phase(
                net, raw_net, optimizer, scaler, replay, args, rng, guard, global_step, progress,
                device, ema, logger if is_main else None, steps=args.teacher_steps * args.accum_steps,
                teacher_share=1.0,
            )
            if is_main:
                candidate()
                score = teacher_report(it, t0, losses)
                if score < best_score:
                    best_score = score
                    save_best(it)
                save_latest(it)
            save_guard("pozitsiyalar", save_data)
            if is_ddp:
                torch.distributed.barrier()
            continue
        cur_sims = round(args.sims + (args.sims_final - args.sims) * progress)
        cur_temp_endgame = temp_endgame_at(args.temp_endgame, args.temp_endgame_final, progress)
        games_this_rank = max(1, args.games_per_iter // world_size + (args.games_per_iter % world_size if rank == 0 else 0))
        if is_main:
            print(f"\n=== Iteratsiya {it + 1} | {progress:.1%} | {hours_now():.2f}/{args.hours:g} soat | "
            f"buffer {replay.size():,}/{replay.capacity():,} | "
            f"sims={cur_sims} ===")
        guard.wait_if_hot()
        t0 = time.time()
        if inbox is not None:
            publish_model(args.actor_dir, raw_net, selfplay_config(cur_sims, cur_temp_endgame), it)
            n_new, stats = inbox.collect(replay, games_this_rank, timeout=args.actor_timeout)
        else:
            if sp is None:
                sp = new_selfplay(it)
            sp.sims = cur_sims
            sp.temp_endgame = cur_temp_endgame
            sp.resign_threshold = args.resign_threshold
            n_new, stats = sp.play_games(games_this_rank, replay, show_progress=is_main)
        sp_secs = time.time() - t0
        args.resign_threshold, resign_note = resign_cal.update(args.resign_threshold, stats.resign_checked, stats.resign_false_positives)
        if is_main:
            fp = stats.resign_fp_rate
            print(f"        self-play: {stats.games} o'yin | {n_new} pozitsiya | "
            f"oq {stats.white_wins} / durang {stats.draws} / qora {stats.black_wins} "
            f"({stats.draw_rate * 100:.0f}% durang) | o'rtacha {stats.avg_length:.0f} ply | "
            f"taslim {stats.resigned} ({stats.resign_rate * 100:.0f}%"
            f"{'' if fp != fp else f', noto`g`ri {fp * 100:.1f}%'}) | {sp_secs:.0f}s")
            if tb_teacher is not None:
                print(f"        tablebase: {stats.tb_games} o'yinni oxirigacha ko'rsatdi | " f"{stats.tb_lessons} dars")
            if resign_note is not None:
                print(f"        [auto-resign] {resign_note}")
            elif (fp == fp and fp > args.resign_fp_target and args.resign_threshold <= -1.0):
                print(f"        [OGOHLANTIRISH] noto'g'ri taslim {fp * 100:.1f}% — "
                f"taslim allaqachon o'chirilgan (threshold -1.00).")
            logger.scalar("selfplay/draw_rate", stats.draw_rate, it)
            logger.scalar("selfplay/avg_plies", stats.avg_length, it)
            logger.scalar("selfplay/resign_rate", stats.resign_rate, it)
            logger.scalar("selfplay/pos_per_sec", n_new / max(sp_secs, 1e-6), it)
        if is_ddp:
            torch.distributed.barrier()
        m_ploss = m_wloss = m_macc = m_wacc = m_mloss = 0.0
        should_train = replay.size() >= args.min_buffer
        if is_ddp:
            t = torch.tensor([1.0 if should_train else 0.0], device=device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
            should_train = t.item() > 0.5
        total_new = float(n_new)
        if is_ddp:
            t = torch.tensor([total_new], device=device, dtype=torch.float64)
            torch.distributed.all_reduce(t)
            total_new = t.item()
        ratio.add(total_new)
        selfplay_total += int(total_new)
        fit_window()
        steps = 0
        if should_train:
            fresh = batch_counts(args, replay, teacher_share)["selfplay"]
            steps = args.accum_steps * ratio.take(fresh * args.accum_steps * world_size)
        if steps:
            eff_blend = blend_at(it, args.value_blend_warmup, args.value_blend)
            m_ploss, m_wloss, m_macc, m_wacc, m_mloss, global_step = train_phase(
                net, raw_net, optimizer, scaler, replay, args, rng, guard,
                global_step, progress, device, ema, logger if is_main else None,
                steps=steps, value_blend=eff_blend, teacher_share=teacher_share,
            )
        elif is_main and not should_train:
            print(f"        buffer kichik ({replay.size():,}/{args.min_buffer:,}) — " f"trening o'tkazib yuborildi")
        teacher_extra = round(teacher_share * args.teacher_steps) if teacher_share > 0.0 else 0
        if teacher_extra:
            *_, global_step = train_phase(
                net, raw_net, optimizer, scaler, replay, args, rng, guard, global_step, progress,
                device, ema, logger if is_main else None, steps=teacher_extra * args.accum_steps,
                teacher_share=1.0,
            )
        if is_main and should_train:
            candidate()
            save_best(it)
        if is_ddp:
            torch.distributed.barrier()
        if is_main:
            fp = stats.resign_fp_rate
            print(
                f"[METRICS] iter={it + 1} "
                f"draw_rate={stats.draw_rate:.3f} avg_plies={stats.avg_length:.1f} "
                f"resign_rate={stats.resign_rate:.3f} "
                f"resign_fp={'NA' if fp != fp else f'{fp:.3f}'} "
                f"loss_policy={m_ploss:.4f} loss_wdl={m_wloss:.4f} "
                f"loss_mlh={m_mloss:.4f} "
                f"acc_move={m_macc:.3f} acc_wdl={m_wacc:.3f} "
                f"buffer={replay.size()} steps={steps} ustoz_steps={teacher_extra} "
                f"ustoz_ulush={teacher_share:.2f} sims={cur_sims} temp_end={cur_temp_endgame:.2f} "
                f"pos_per_s={n_new / max(sp_secs, 1e-6):.0f} "
                f"wave_fill={stats.wave_fill:.2f} eval_share={stats.eval_secs / max(sp_secs, 1e-6):.2f} "
                f"sp_s={sp_secs:.0f} elapsed_h={elapsed_h:.2f}"
            )
            save_latest(it)
        save_guard("pozitsiyalar", save_data)
    if is_main:
        print("\nTugadi.")

if __name__ == "__main__":
    main()
