from __future__ import annotations

import os
import glob
import lessons
import chess_engine_rs as rs
from typing import NamedTuple

class Rec(NamedTuple):
    fen: str
    history: list[str]
    policy: dict[int, float]
    z: int
    q: float
    plies_left: int
    rep2: bool
    rep3: bool

def records(replay, source: str = "selfplay") -> list[Rec]:
    rows = (replay.get(source, i) for i in range(replay.size(source)))
    return [Rec(r[0], r[1], dict(r[2]), *r[3:]) for r in rows]

def load_lessons(replay, folder: str):
    for path in sorted(glob.glob(os.path.join(folder, "*.parquet"))):
        with open(path, "rb") as f:
            for _, _, part in lessons.blocks(f.read()):
                replay.push_lessons(part, len(part))
    return replay

def play(sp, n_games: int):
    replay = rs.Replay(1_000_000)
    n, stats = sp.play_games(n_games, replay, show_progress=False)
    out = records(replay)
    assert n == len(out)
    return out, stats
