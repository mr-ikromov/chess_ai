from __future__ import annotations

import math
import stat
import chess
import pytest
import random
import numpy as np
import evaluate as ev
import chess_engine_rs as rs

SF = ev.find_stockfish()
needs_sf = pytest.mark.skipif(SF is None, reason="Stockfish o'rnatilmagan")
A = rs.action_size()

def noise_eval(seed):
    def f(x):
        key = (x * np.arange(1, x.shape[1] + 1, dtype=np.float32)).sum(1)
        out = np.stack([np.random.default_rng([seed, int(abs(k))]).normal(size=A) for k in key])
        return out.astype(np.float32), np.zeros(len(x), np.float32)
    return f

def test_interval_really_covers_the_true_score_95_percent():
    rng = random.Random(1)
    for p_win, p_draw in ((0.5, 0.3), (0.1, 0.2), (0.85, 0.1)):
        true = p_win + 0.5 * p_draw
        hit = 0
        for _ in range(1500):
            def g(p_win=p_win, p_draw=p_draw):
                u = rng.random()
                return 1.0 if u < p_win else 0.5 if u < p_win + p_draw else 0.0
            _, lo, hi = ev.score_interval([(g() + g()) / 2 for _ in range(30)])
            hit += lo <= true <= hi
        assert 0.92 <= hit / 1500 <= 0.995, f"{true}: qamrov {hit / 1500:.3f}"

def test_interval_never_claims_certainty_from_few_games():
    m, lo, hi = ev.score_interval([1.0] * 5)
    assert m == 1.0 and hi == 1.0 and lo < 0.75, "5 juft yutuqdan 100% xulosa chiqarildi"
    m, lo, hi = ev.score_interval([0.0] * 5)
    assert m == 0.0 and lo == 0.0 and hi > 0.25
    with pytest.raises(ValueError):
        ev.score_interval([])

def test_fit_elo_recovers_a_known_strength():
    rng = random.Random(2)
    inside = 0
    for _ in range(200):
        res = []
        for opp in (1320, 1500, 1700):
            p = 1 / (1 + 10 ** ((opp - 1550) / 400))
            res.append((opp, [((rng.random() < p) + (rng.random() < p)) / 2 for _ in range(40)]))
        f = ev.fit_elo(res)
        inside += f.low <= 1550 <= f.high
    assert inside / 200 >= 0.93

def test_fit_elo_gives_a_bound_not_a_number_when_saturated():
    lost = ev.fit_elo([(1320, [0.0] * 20)])
    assert lost.elo is None and lost.low is None and lost.high < 1320
    won = ev.fit_elo([(1320, [1.0] * 20)])
    assert won.elo is None and won.high is None and won.low > 1320
    assert "past" in str(lost) and "yuqori" in str(won)
    assert str(ev.fit_elo([])) == "noma'lum"

def test_match_result_agrees_with_python_chess(monkeypatch):
    made = []
    orig = rs.MatchGames
    monkeypatch.setattr(ev.rs, "MatchGames", lambda s: made.append(orig(s)) or made[-1])
    ops = ev.load_openings()
    a, b = ev.InstantPlayer(noise_eval(1)), ev.RandomPlayer(3)
    r = ev.play_match(a, b, 24, ops, seed=5, parallel=8)
    want, seen = [0, 0, 0], []
    for games in made:
        for i in range(len(games)):
            board = chess.Board()
            for m in games.moves(i):
                board.push_uci(m)
            o = board.outcome(claim_draw=False)
            w = 0 if (o is None or o.winner is None) else (1 if o.winner else -1)
            if o is None:
                assert board.is_repetition(3) or board.halfmove_clock >= 100 or board.ply() >= 512
            assert games.winner(i) == w
            want[1 - (w if i % 2 == 0 else -w)] += 1
            seen.append(tuple(games.moves(i)[:8]))
    assert [r.wins, r.draws, r.losses] == want
    assert r.games == 24 and len(r.pairs) == 12
    assert seen[0::2] == seen[1::2], "juftlikdagi ikki o'yin debyuti har xil"
    assert len(set(seen)) == 12, "debyutlar takrorlandi"
    assert abs(sum(r.pairs) / 12 - (want[0] + want[1] / 2) / 24) < 1e-9

def test_match_is_reproducible_and_symmetric():
    ops = ev.load_openings()
    def run(x, y):
        return ev.play_match(x, y, 20, ops, seed=1)
    r1 = run(ev.InstantPlayer(noise_eval(1)), ev.InstantPlayer(noise_eval(2)))
    r2 = run(ev.InstantPlayer(noise_eval(1)), ev.InstantPlayer(noise_eval(2)))
    assert r1.pairs == r2.pairs
    back = run(ev.InstantPlayer(noise_eval(2)), ev.InstantPlayer(noise_eval(1)))
    assert sorted(1 - p for p in back.pairs) == sorted(r1.pairs), "joy almashsa natija aks bo'lmadi"
    same = run(ev.InstantPlayer(noise_eval(7)), ev.InstantPlayer(noise_eval(7)))
    assert set(same.pairs) == {0.5}, "o'ziga qarshi model 50% dan farqli natija berdi"

def test_search_mode_uses_the_requested_sims():
    calls = {"n": 0}
    base = noise_eval(1)
    def counted(x):
        calls["n"] += len(x)
        return base(x)
    games = rs.MatchGames([(None, [])])
    ev.SearchPlayer(counted, 16).play(games, [0])
    small, calls["n"] = calls["n"], 0
    games = rs.MatchGames([(None, [])])
    ev.SearchPlayer(counted, 64).play(games, [0])
    assert 16 <= small <= 17 and 64 <= calls["n"] <= 65

@pytest.fixture(scope="module")
def tb3():
    return rs.Tablebase.generate_3piece()

def oracle(tb):
    sq = rs.sq_features()
    def f(x):
        out = np.zeros((len(x), A), np.float32)
        for k, row in enumerate(x):
            b = chess.Board(None)
            cells = row[: 64 * sq].reshape(64, sq)
            for s in range(64):
                for p in range(6):
                    if cells[s, p]:
                        b.set_piece_at(s, chess.Piece(p + 1, True))
                    if cells[s, 6 + p]:
                        b.set_piece_at(s, chess.Piece(p + 1, False))
            out[k, tb.optimal_fen(b.fen())[2]] = 1.0
        return out, np.zeros(len(x), np.float32)
    return f

def test_exam_gives_full_marks_to_a_perfect_player_and_not_to_a_random_one(tb3):
    perfect = ev.endgame_exam(oracle(tb3), tb3, n=20)
    assert set(perfect) == {"KQ-K", "KR-K", "KP-K"}
    assert all(w == n == 20 for w, n in perfect.values()), perfect
    weak = ev.endgame_exam(noise_eval(3), tb3, n=20)
    assert sum(w for w, _ in weak.values()) <= 6, weak

def test_optimal_moves_match_python_chess_search(tb3):
    def val(b):
        if b.is_checkmate():
            return -1, 0
        if b.is_stalemate() or b.is_insufficient_material():
            return 0, 0
        return tb3.probe_fen(b.fen())
    checked = 0
    for fen in tb3.sample_wins("R", "", 40, 3) + tb3.sample_wins("P", "", 40, 4):
        b = chess.Board(fen)
        assert b.is_valid() and b.turn == chess.WHITE
        wdl, dtm, acts = tb3.optimal_fen(fen)
        kids = {}
        for m in b.legal_moves:
            b.push(m)
            kids[b.board_fen()] = val(b)
            b.pop()
        best = min(d for w, d in kids.values() if w == -1)
        want = {k for k, v in kids.items() if v == (-1, best)}
        got = set()
        for a in acts:
            g = rs.GameState.from_fen(fen)
            g.apply(a)
            got.add(g.fen().split()[0])
        assert wdl == 1 and dtm == best + 1 and got == want, fen
        checked += 1
    assert checked == 80

def test_opening_file_is_legal_unique_and_long_enough():
    ops = ev.load_openings()
    ends = set()
    for o in ops:
        b = chess.Board()
        for m in o:
            b.push_uci(m)
        assert len(o) == 8 and not b.is_game_over()
        ends.add(b.epd())
    assert len(ends) == len(ops) >= 400

def test_bad_inputs_give_clear_errors(tmp_path):
    with pytest.raises(ValueError, match="noma'lum raqib"):
        ev.make_opponent("sf", SF)
    with pytest.raises(ValueError, match="kamida 2"):
        ev.play_match(ev.RandomPlayer(), ev.RandomPlayer(), 1, [[]])
    with pytest.raises(ValueError, match="qonuniy emas"):
        rs.MatchGames([(None, ["e2e5"])])
    g = rs.MatchGames([(None, [])])
    with pytest.raises(ValueError, match="logits shakli"):
        g.apply_policy([0], np.zeros((1, 10), np.float32))
    with pytest.raises(IndexError):
        g.fen(3)

def test_a_dead_engine_raises_instead_of_hanging(tmp_path):
    fake = tmp_path / "fake"
    fake.write_text("#!/bin/sh\nread x\necho uciok\nread y\necho readyok\nread z\nexit 1\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    e = ev.UciEngine(str(fake), {}, timeout=5)
    with pytest.raises((RuntimeError, BrokenPipeError)):
        e.go(None, [], "nodes 1")
    e.close()

@needs_sf
def test_stockfish_opponent_plays_whole_games():
    opp = ev.make_opponent("sf1320", SF)
    try:
        r = ev.play_match(ev.RandomPlayer(1), opp, 4, ev.load_openings())
    finally:
        opp.close()
    assert r.games == 4 and r.wins == 0 and r.losses >= 2, "Stockfish tasodifiyni yutmadi"
    assert math.isfinite(r.seconds)

def test_result_line_never_invents_an_elo_for_a_clean_sweep():
    lost = ev.MatchResult("x", 0, 0, 20, 0, [0.0] * 10, 1.0).line()
    won = ev.MatchResult("x", 20, 0, 0, 0, [1.0] * 10, 1.0).line()
    assert "dan past" in lost and "dan yuqori" in won and "1600" not in lost + won
