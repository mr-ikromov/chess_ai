from __future__ import annotations

import chess
import train
import pytest
import argparse
import itertools
import numpy as np
from records import records
import chess_engine_rs as rs
from selfplay import SelfPlay
from evaluate import load_openings

def noisy(x):
    rng = np.random.default_rng(int(np.abs(x).sum() * 1000) % 2**32)
    n = x.shape[0]
    return (rng.normal(size=(n, rs.action_size())).astype(np.float32),
            rng.uniform(-0.2, 0.2, n).astype(np.float32))

def play_with_teacher(tb, n_games, **kw):
    replay = rs.Replay(1_000_000, tablebase=1_000_000)
    sp = SelfPlay(noisy, n_parallel=min(n_games, 32), sims=kw.pop("sims", 4), seed=3,
                  openings=load_openings(), tablebase=tb, **kw)
    _, stats = sp.play_games(n_games, replay, show_progress=False)
    return records(replay), records(replay, "tablebase"), stats

def exact(tb, b: chess.Board) -> tuple[int, int]:
    if b.is_checkmate():
        return -1, 0
    if b.is_stalemate() or b.is_insufficient_material():
        return 0, 0
    return tb.optimal_fen(b.fen())[:2]

def check_lesson(tb, r) -> None:
    b = chess.Board(r.fen)
    assert b.is_valid(), r.fen
    moves = {}
    for m in b.legal_moves:
        b.push(m)
        moves[b.fen().split(" ")[0]] = exact(tb, b)
        b.pop()
    best = max(-w for w, _ in moves.values())
    lengths = [d for w, d in moves.values() if -w == best]
    dtm = 0 if best == 0 else 1 + (min(lengths) if best > 0 else max(lengths))
    assert (r.z, r.plies_left, r.q) == ({1: 0, 0: 1, -1: 2}[best], dtm, best), r.fen
    taught = set()
    for a in r.policy:
        g = rs.GameState.from_fen(r.fen)
        g.apply(a)
        taught.add(g.fen().split(" ")[0])
    want = {p for p, (w, d) in moves.items() if -w == best and (best == 0 or d == dtm - 1)}
    assert taught == want, r.fen
    assert best == 0 or b.halfmove_clock + dtm <= 100, "50-yurish qoidasi yutuqni bekor qiladi"

def check_chain(lessons) -> tuple[int, int]:
    games = mates = 0
    for r, nxt in itertools.zip_longest(lessons, lessons[1:]):
        if r.z == 1:
            continue
        b = chess.Board(r.fen)
        assert r.history, "dars tarixsiz"
        if r.plies_left == 1:
            mates += 1
            for a in r.policy:
                g = rs.GameState.from_fen(r.fen)
                g.apply(a)
                assert chess.Board(g.fen()).is_checkmate(), r.fen
            continue
        assert nxt is not None and nxt.plies_left == r.plies_left - 1, "o'yin matgacha bormadi"
        after = set()
        for m in b.legal_moves:
            b.push(m)
            after.add(" ".join(b.fen(en_passant="fen").split(" ")[i] for i in (0, 1, 4, 5)))
            b.pop()
        f = nxt.fen.split(" ")
        assert " ".join(f[i] for i in (0, 1, 4, 5)) in after, "keyingi dars shu o'yindan emas"
        assert nxt.history[0].split(" ")[0] == r.fen.split(" ")[0], "tarix noto'g'ri"
        assert nxt.history[1:] == r.history[: len(nxt.history) - 1], "tarix uzilgan"
        games += 1
    return games, mates

@pytest.fixture(scope="module")
def tb():
    return rs.Tablebase.generate_3piece()

def test_lessons_come_from_real_games_and_are_exact(tb):
    recs, lessons, stats = play_with_teacher(tb, 60)
    assert stats.tb_games > 0 and stats.tb_lessons == len(lessons) > 20
    assert stats.white_wins + stats.black_wins + stats.draws == 60
    for r in lessons:
        check_lesson(tb, r)
    _, mates = check_chain(lessons)
    assert mates > 0
    assert all(int(r.fen.split(" ")[5]) > 10 for r in lessons), "yurish raqami haqiqiy emas"
    assert all(sum(c.isalpha() for c in r.fen.split(" ")[0]) == 3 for r in lessons)
    assert all(tb.probe_fen(r.fen) is None for r in recs), "model o'qituvchi o'rniga o'ynadi"

def test_search_gets_no_answers_from_the_tablebase():
    assert not hasattr(rs.Searcher(sims=4), "set_tablebase")

def test_teacher_changes_nothing_before_the_endgame(tb):
    base = {"sims": 16, "temp_moves": 0}
    with_tb, _, _ = play_with_teacher(tb, 1, **base)
    without, _, _ = play_with_teacher(None, 1, **base)
    assert len(with_tb) > 20
    for a, b in zip(with_tb, without, strict=False):
        assert (a.fen, a.policy, a.q) == (b.fen, b.policy, b.q)

def test_starting_pool_has_history_and_exact_answers(tb):
    replay = rs.Replay(1, tablebase=2000)
    assert sum(replay.push_tablebase(tb, 1000, 3, 11)) == 1000
    lessons = records(replay, "tablebase")
    for r in lessons:
        check_lesson(tb, r)
    assert {len(r.history) for r in lessons} == set(range(9))
    assert len({r.fen.split(" ")[5] for r in lessons}) > 50, "yurish raqami bir xil"

def test_few_lessons_are_not_repeated_too_often(tb):
    def share(n_lessons, n_games, frac=0.15):
        sizes = {"selfplay": n_games, "tablebase": n_lessons}
        fake = argparse.Namespace(size=lambda source="selfplay": sizes[source])
        return train.tablebase_share(
            argparse.Namespace(batch_size=1000, tb_distill_frac=frac), fake)
    assert share(0, 1000) == 0
    assert share(0, 0) == 0
    assert share(10, 990) == 10, "kam dars haddan tashqari takrorlanadi"
    assert share(50_000, 50_000) == 150
    assert share(50_000, 0, 0.99) == 990
