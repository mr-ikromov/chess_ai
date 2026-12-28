from __future__ import annotations

import chess
import pytest
import numpy as np
import chess_engine_rs as rs

A = rs.action_size()
INPUT = rs.input_size()

@pytest.mark.parametrize("fen", [
    "8/8/8/8/8/8/8/8 w - - 0 1",
    "8/8/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/K3K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
    "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
])
def test_invalid_fen_raises_instead_of_panicking(fen):
    board_ok = True
    try:
        rs.GameState.from_fen(fen).legal_actions()
    except ValueError:
        board_ok = False
    expect_ok = fen == "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    assert board_ok == expect_ok, f"{fen}: kutilgan qabul={expect_ok}"

def test_searcher_rejects_invalid_fen():
    s = rs.Searcher(sims=4)
    with pytest.raises(ValueError):
        s.set_position("8/8/8/8/8/8/8/8 w - - 0 1", [])

def test_castling_rights_are_cleaned_like_python_chess():
    cases = [
        "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/R3K3 w KQ - 0 1",
        "r3k3/8/8/8/8/8/8/4K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4KR2 w K - 0 1",
    ]
    for fen in cases:
        g = rs.GameState.from_fen(fen)
        ref = chess.Board(fen)
        assert len(g.legal_actions()) == ref.legal_moves.count(), f"yurishlar soni farq: {fen}"
        assert g.fen().split()[2] == ref.fen().split()[2], f"rokirovka maydoni farq: {fen}"
        for a in g.legal_actions():
            c = rs.GameState.from_fen(fen)
            c.apply(a)

def test_real_castling_rights_are_preserved():
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    g = rs.GameState.from_fen(fen)
    assert g.fen().split()[2] == "KQkq"
    assert len(g.legal_actions()) == chess.Board(fen).legal_moves.count()

def _first_wave(forest):
    x = forest.collect()
    return x.shape[0]

@pytest.mark.parametrize("bad", ["kam_qator", "kam_ustun", "bo'sh_values", "ortiqcha_qator"])
def test_selfplay_apply_rejects_wrong_shapes(bad):
    f = rs.SelfPlayForest(2, 2, 8)
    m = _first_wave(f)
    assert m > 0
    shapes = {
        "kam_qator": (np.zeros((max(m - 1, 0), A), np.float32), np.zeros(m, np.float32)),
        "kam_ustun": (np.zeros((m, 10), np.float32), np.zeros(m, np.float32)),
        "bo'sh_values": (np.zeros((m, A), np.float32), np.zeros(0, np.float32)),
        "ortiqcha_qator": (np.zeros((m + 3, A), np.float32), np.zeros(m + 3, np.float32)),
    }
    logits, values = shapes[bad]
    with pytest.raises(ValueError):
        f.apply(logits, values)

def test_searcher_apply_rejects_wrong_shapes():
    s = rs.Searcher(sims=8)
    s.set_position(None, [])
    m = s.collect().shape[0]
    assert m > 0
    with pytest.raises(ValueError):
        s.apply(np.zeros((m, 5), np.float32), np.zeros(m, np.float32))

def test_correct_shapes_still_work():
    f = rs.SelfPlayForest(2, 2, 8)
    m = _first_wave(f)
    assert m > 0
    f.apply(np.zeros((m, A), np.float32), np.zeros(m, np.float32))
    _, errors = f.check_integrity()
    assert errors == 0
    assert f.collect().shape[1] == INPUT
    assert not f.is_done(), "8 sims dan keyin o'yin tugab qolmasligi kerak"

def _drive(forest, max_waves=200_000):
    waves = 0
    while not forest.is_done():
        x = forest.collect()
        m = x.shape[0]
        forest.apply(np.zeros((m, A), np.float32), np.zeros(m, np.float32))
        waves += 1
        assert waves < max_waves, "cheksiz sikl"
    return waves

def test_zero_parallel_selfplay_terminates():
    f = rs.SelfPlayForest(0, 2, 8)
    _drive(f)
    assert f.white_wins + f.black_wins + f.draws == 2

def test_zero_target_games_is_immediately_done():
    assert rs.SelfPlayForest(4, 0, 8).is_done()

def test_apply_rejects_out_of_range_action():
    for action in (A, A + 1, 10**6):
        g = rs.GameState()
        with pytest.raises(ValueError):
            g.apply(action)

def _fill_drive(forest, logit_fill, value_fill, max_waves=20_000):
    waves = 0
    while not forest.is_done():
        x = forest.collect()
        m = x.shape[0]
        forest.apply(np.full((m, A), logit_fill, np.float32),
                     np.full(m, value_fill, np.float32))
        waves += 1
        assert waves < max_waves, "cheksiz sikl"
    return waves

@pytest.mark.parametrize("logit,value", [
    (np.nan, 0.0), (0.0, np.nan), (np.nan, np.nan),
    (np.inf, 0.0), (-np.inf, 0.0), (0.0, np.inf), (0.0, -np.inf),
    (1e30, 0.0), (-1e30, 1e30),
])
def test_selfplay_survives_nonfinite_evaluations(logit, value):
    f = rs.SelfPlayForest(2, 2, 12)
    _fill_drive(f, logit, value)
    assert f.white_wins + f.black_wins + f.draws == 2

def test_tree_stays_intact_under_nan():
    for fill in (0.0, np.nan, np.inf, -np.inf):
        s = rs.Searcher(sims=40, leaves_per_wave=1)
        s.set_position(None, [])
        waves = 0
        while not s.is_done():
            x = s.collect()
            m = x.shape[0]
            if m > 0:
                s.apply(np.full((m, A), fill, np.float32), np.zeros(m, np.float32))
            waves += 1
            assert waves < 10_000
        visits = s.root_visits()
        actions = [a for a, _ in visits]
        assert len(actions) == 20, f"fill={fill}: root'da {len(actions)} bola (20 kutilgan)"
        assert len(set(actions)) == 20, f"fill={fill}: takroriy bolalar"
        checked, errors = s.check_integrity()
        assert errors == 0, f"fill={fill}: daraxt yaxlitligi buzildi ({errors} xato)"
        assert checked > 0

def test_forest_tree_stays_intact_under_nan():
    f = rs.SelfPlayForest(2, 2, 16)
    waves = 0
    while not f.is_done():
        x = f.collect()
        m = x.shape[0]
        f.apply(np.full((m, A), np.nan, np.float32), np.full(m, np.nan, np.float32))
        _, errors = f.check_integrity()
        assert errors == 0, "NaN ostida forest daraxti buzildi"
        waves += 1
        assert waves < 20_000

def test_root_q_is_finite_even_with_nan_values():
    s = rs.Searcher(sims=16)
    s.set_position(None, [])
    while not s.is_done():
        x = s.collect()
        m = x.shape[0]
        if m > 0:
            s.apply(np.zeros((m, A), np.float32), np.full(m, np.nan, np.float32))
    assert np.isfinite(s.root_q()), "root_q chekli emas"
    assert s.best_move() is not None

def test_nan_search_still_picks_legal_move():
    import chess
    s = rs.Searcher(sims=32)
    s.set_position(None, ["e2e4"])
    while not s.is_done():
        x = s.collect()
        m = x.shape[0]
        if m > 0:
            s.apply(np.full((m, A), np.nan, np.float32), np.zeros(m, np.float32))
    mv = s.best_move()
    assert mv in {x.uci() for x in chess.Board(s.fen()).legal_moves}

def _run_searcher(s):
    while not s.is_done():
        x = s.collect()
        m = x.shape[0]
        if m > 0:
            s.apply(np.zeros((m, A), np.float32), np.zeros(m, np.float32))

def test_identical_position_keeps_tree():
    s = rs.Searcher(sims=24, leaves_per_wave=1)
    s.set_position(None, ["e2e4"])
    _run_searcher(s)
    before = sum(v for _, v in s.root_visits())
    assert before > 0
    s.set_position(None, ["e2e4"])
    after = sum(v for _, v in s.root_visits())
    assert after == before, f"daraxt tashlandi: {before} -> {after}"
    _run_searcher(s)
    assert sum(v for _, v in s.root_visits()) > before

def test_integrity_holds_across_tree_reuse():
    s = rs.Searcher(sims=24, leaves_per_wave=2)
    for moves in ([], ["e2e4"], ["e2e4", "e7e5"], ["e2e4", "e7e5", "g1f3"]):
        s.set_position(None, moves)
        _run_searcher(s)
        _, errors = s.check_integrity()
        assert errors == 0, f"{moves} dan keyin daraxt buzildi"
