from __future__ import annotations

import math

def lr_at(step: int, progress: float, base_lr: float, warmup: int, eta_min: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    p = min(max(progress, 0.0), 1.0)
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * p))

def progress_at(hours: float, total_hours: float, it: int, iterations: int | None) -> float:
    p = hours / max(total_hours, 1e-9)
    if iterations:
        p = max(p, it / iterations)
    return min(max(p, 0.0), 1.0)

def blend_at(it: int, warmup: int, target: float) -> float:
    if warmup <= 0 or it >= warmup:
        return target
    frac = it / float(warmup)
    return 1.0 + (target - 1.0) * frac

def teacher_share_at(progress: float, frac: float, mix: float = 0.5) -> float:
    if progress < frac:
        return 1.0
    return mix * max(0.0, 1.0 - progress) / (1.0 - frac)

def temp_endgame_at(start: float, final: float | None, progress: float) -> float:
    if final is None:
        return start
    p = min(max(progress, 0.0), 1.0)
    return start + (final - start) * p

def selfplay_window(total: int, cap: int, floor: int) -> int:
    c, alpha, beta = 250_000, 0.75, 0.4
    window = c * (1.0 + beta * ((max(total, 1) / c) ** alpha - 1.0) / alpha)
    return int(min(cap, max(floor, window)))

def stage_at(ends: list[float], hours: float) -> int:
    for i, end in enumerate(ends):
        if hours < end:
            return i
    return len(ends) - 1
