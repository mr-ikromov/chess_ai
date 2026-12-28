from __future__ import annotations

import pytest
import numpy as np
from records import play
import chess_engine_rs as rs
from selfplay import SelfPlay

ACTION_SIZE = rs.action_size()
INPUT_SIZE = rs.input_size()

def drive_searcher(s, max_waves: int = 100_000) -> int:
    waves = 0
    while not s.is_done():
        x = s.collect()
        if x.shape[0] > 0:
            s.apply(np.zeros((x.shape[0], ACTION_SIZE), dtype=np.float32),
                    np.zeros(x.shape[0], dtype=np.float32))
        waves += 1
        assert waves < max_waves, "qidiruv tugamadi"
    return waves

def mock_eval(x):
    rng = np.random.default_rng(int(abs(x.sum() * 1000)) % (2**31))
    logits = rng.normal(0, 0.1, size=(x.shape[0], ACTION_SIZE)).astype(np.float32)
    return logits, np.zeros(x.shape[0], dtype=np.float32)

def _play(n_games=3, **kw):
    kw.setdefault("n_parallel", 3)
    kw.setdefault("sims", 12)
    kw.setdefault("temp_moves", 8)
    kw.setdefault("opening_random_plies", 4)
    kw.setdefault("seed", 3)
    sp = SelfPlay(mock_eval, **kw)
    return play(sp, n_games)

def test_selfplay_record_format():
    positions, stats = _play(3)
    assert stats.games == 3
    assert len(positions) > 0
    for r in positions[:50]:
        assert len(r.history) <= 8
        assert abs(sum(r.policy.values()) - 1.0) < 1e-4
        assert r.z in (0, 1, 2)
        assert -1.0 <= r.q <= 1.0
        assert r.plies_left >= 0
        assert set(r.policy) <= set(rs.GameState.from_fen(r.fen).legal_actions())

def test_selfplay_stats_consistent():
    positions, stats = _play(4, n_parallel=2)
    assert stats.white_wins + stats.black_wins + stats.draws == stats.games == 4
    assert stats.avg_length > 0
    assert 0.0 <= stats.draw_rate <= 1.0

def test_selfplay_deterministic_with_seed():
    a, sa = _play(3, seed=11)
    b, sb = _play(3, seed=11)
    assert (sa.white_wins, sa.draws, sa.total_plies) == (sb.white_wins, sb.draws, sb.total_plies)
    assert a == b

def test_resign_shortens_games():
    def material_eval(x):
        val = np.array([1, 3, 3, 5, 9, 0], dtype=np.float32)
        sq = x[:, : 64 * rs.sq_features()].reshape(x.shape[0], 64, rs.sq_features())
        diff = (sq[:, :, 0:6] * val).sum(axis=(1, 2)) - (sq[:, :, 6:12] * val).sum(axis=(1, 2))
        v = np.clip(diff / 5.0, -1.0, 1.0).astype(np.float32)
        return np.zeros((x.shape[0], ACTION_SIZE), dtype=np.float32), v
    def run(threshold):
        sp = SelfPlay(material_eval, n_parallel=4, sims=16, temp_moves=6,
                      opening_random_plies=6, seed=5, resign_threshold=threshold,
                      resign_playthrough=0.0)
        return play(sp, 8)[1]
    off = run(-1.0)
    on = run(-0.9)
    assert off.resigned == 0
    assert on.resigned > 0
    assert on.total_plies < off.total_plies

def test_searcher_finds_mate_in_one():
    s = rs.Searcher(sims=400, c_puct=1.6, fpu=0.2, leaves_per_wave=4)
    s.set_position("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", [])
    drive_searcher(s)
    assert s.is_done(), "qidiruv to'liq bajarilmadi"
    assert sum(v for _, v in s.root_visits()) >= 400, "so'ralgan sims bajarilmadi"
    assert s.best_move() == "a1a8"
    assert s.root_q() > 0.0

def test_searcher_rejects_illegal_move():
    s = rs.Searcher(sims=10)
    with pytest.raises(ValueError):
        s.set_position(None, ["e2e5"])

@pytest.mark.parametrize("kwargs", [
    {"sims": 0}, {"n_parallel": 0}, {"leaves_per_wave": 0},
    {"resign_playthrough": 1.5}, {"resign_playthrough": -0.1},
])
def test_selfplay_rejects_invalid_config(kwargs):
    args = {"n_parallel": 2, "sims": 8}
    args.update(kwargs)
    with pytest.raises(ValueError):
        SelfPlay(mock_eval, **args)

def test_recorded_pi_always_sums_to_one():
    for sims in (1, 2, 16):
        positions, _ = _play(2, n_parallel=2, sims=sims, seed=13)
        assert positions
        for rec in positions:
            assert abs(sum(rec.policy.values()) - 1.0) < 1e-4, f"sims={sims} da pi yig'indisi noto'g'ri"

MANY_MATES = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"

@pytest.mark.parametrize("sims", [50, 250])
def test_search_completes_despite_terminal_children(sims):
    s = rs.Searcher(sims=sims, c_puct=1.6, fpu=0.2, leaves_per_wave=1)
    s.set_position(MANY_MATES, [])
    drive_searcher(s)
    total = sum(v for _, v in s.root_visits())
    assert s.is_done()
    assert total >= sims, f"{sims} sims so'raldi, {total} ziyorat bajarildi"
    _, errors = s.check_integrity()
    assert errors == 0

def test_search_finds_mate_among_many_terminal_children():
    import chess
    s = rs.Searcher(sims=800, c_puct=1.6, fpu=0.2, leaves_per_wave=1)
    s.set_position(MANY_MATES, [])
    drive_searcher(s)
    mv = s.best_move()
    b = chess.Board(MANY_MATES)
    b.push(chess.Move.from_uci(mv))
    assert b.is_checkmate(), f"to'liq qidiruv matni topmadi: {mv}"

def test_resign_false_positive_rate_is_measured():
    def material_eval(x):
        val = np.array([1, 3, 3, 5, 9, 0], dtype=np.float32)
        sq = x[:, : 64 * rs.sq_features()].reshape(x.shape[0], 64, rs.sq_features())
        diff = (sq[:, :, 0:6] * val).sum(axis=(1, 2)) - (sq[:, :, 6:12] * val).sum(axis=(1, 2))
        return (np.zeros((x.shape[0], ACTION_SIZE), dtype=np.float32),
                np.clip(diff / 5.0, -1.0, 1.0).astype(np.float32))
    sp = SelfPlay(material_eval, n_parallel=4, sims=16, temp_moves=6,
                  opening_random_plies=6, seed=31,
                  resign_threshold=-0.9, resign_playthrough=1.0)
    _, stats = play(sp, 8)
    assert stats.resigned == 0, "playthrough o'yinda taslim bo'lmasligi kerak"
    assert stats.resign_checked > 0, "chegara hech qachon kuzatilmadi"
    rate = stats.resign_fp_rate
    assert 0.0 <= rate <= 1.0 and rate == rate, "fp darajasi hisoblanmadi"

def test_resign_fp_rate_is_nan_without_measurements():
    _, stats = _play(1, n_parallel=1, sims=8, seed=32)
    assert stats.resign_checked == 0
    assert stats.resign_fp_rate != stats.resign_fp_rate, "o'lchovsiz holatda NaN kutilgan"

def test_playout_cap_reduces_recorded_positions():
    full, st_full = _play(6, n_parallel=6, sims=32, seed=21)
    capped, st_cap = _play(6, n_parallel=6, sims=32, seed=21,
                           fast_sims=8, full_search_prob=0.25)
    assert st_full.games == 6 and st_cap.games == 6, "o'yinlar tugamadi"
    assert len(capped) > 0, "cap rejimida yozuv yo'q"
    assert len(capped) < len(full), (
        f"cap pozitsiyalarni kamaytirmadi: {len(capped)} vs {len(full)}"
    )

def test_playout_cap_default_is_disabled():
    a, _ = _play(4, n_parallel=4, sims=16, seed=22)
    b, _ = _play(4, n_parallel=4, sims=16, seed=22, fast_sims=0, full_search_prob=1.0)
    assert len(a) == len(b), "standart sozlama xulqni o'zgartirdi"

def test_forced_playouts_keep_the_policy_target_valid():
    forced, st = _play(4, n_parallel=4, sims=256, seed=31, forced_playout_k=2.0)
    assert st.games == 4, "forced rejimda o'yinlar tugamadi"
    assert len(forced) > 0, "forced rejimda yozuv yo'q"
    for r in forced:
        assert abs(sum(r.policy.values()) - 1.0) < 1e-4
        assert all(p > 0.0 for p in r.policy.values())
        assert set(r.policy) <= set(rs.GameState.from_fen(r.fen).legal_actions())

def test_forced_playouts_default_is_disabled():
    a, _ = _play(4, n_parallel=4, sims=32, seed=32)
    b, _ = _play(4, n_parallel=4, sims=32, seed=32, forced_playout_k=0.0)
    assert len(a) == len(b), "standart sozlama xulqni o'zgartirdi"
    assert a == b, "k=0 natijani o'zgartirdi"

def test_selfplay_rejects_bad_search_params():
    for kw in ({"fast_sims": -1}, {"full_search_prob": 1.5},
               {"full_search_prob": -0.1}, {"forced_playout_k": -1.0}):
        with pytest.raises(ValueError):
            SelfPlay(mock_eval, **kw)

def _noisy_eval(seed):
    def ev(x):
        r = np.random.default_rng((int(abs(x.sum() * 1000)) + seed) % (2**31))
        return (r.normal(0, 0.1, (x.shape[0], ACTION_SIZE)).astype(np.float32),
                r.normal(0, 0.5, x.shape[0]).astype(np.float32).clip(-1, 1))
    return ev

def test_playout_cap_does_not_inflate_false_resignations():
    def measure(**kw):
        rates, checked, false = [], 0, 0
        for s in (11, 22, 33):
            sp = SelfPlay(_noisy_eval(s), n_parallel=16, sims=128, temp_moves=10,
                          opening_random_plies=0, seed=s, resign_threshold=-0.15,
                          resign_playthrough=0.3, **kw)
            _, st = play(sp, 16)
            rates.append(st.resign_rate)
            checked += st.resign_checked
            false += st.resign_false_positives
        return float(np.mean(rates)), checked, false
    plain_rate, _, _ = measure()
    cap_rate, cap_checked, cap_false = measure(fast_sims=32, full_search_prob=0.25)
    assert cap_rate <= plain_rate + 0.15, (
        f"cap taslim nisbatini oshirdi: {cap_rate:.1%} vs {plain_rate:.1%}"
    )
    assert cap_false <= max(1, 0.25 * cap_checked), (
        f"cap bilan noto'g'ri taslim ko'p: {cap_false}/{cap_checked}"
    )

def test_moves_left_target_never_saturates():
    from network import MLH_SCALE
    assert float(rs.max_plies()) == MLH_SCALE, (
        f"MLH_SCALE ({MLH_SCALE}) MAX_PLIES ({rs.max_plies()}) dan ajralib ketdi"
    )
    pos, _ = _play(8, n_parallel=8, sims=48, temp_moves=20, seed=9,
                   opening_random_plies=0)
    pl = np.array([p.plies_left for p in pos], dtype=np.float64)
    assert len(pos) > 100, f"namuna juda kichik: {len(pos)}"
    sat = (pl >= MLH_SCALE).mean()
    assert sat == 0.0, f"target {sat:.1%} yozuvda to'yindi"
    assert pl.max() <= rs.max_plies(), f"plies_left chegaradan oshdi: {pl.max()}"

def test_two_streams_overlap_search_with_evaluation():
    import time
    import threading
    gpu, state = threading.Lock(), {"inside": 0, "max": 0}
    guard = threading.Lock()
    def slow_eval(x):
        with guard:
            state["inside"] += 1
            state["max"] = max(state["max"], state["inside"])
        with gpu:
            time.sleep(0.005)
            out = mock_eval(x)
        with guard:
            state["inside"] -= 1
        return out
    sp = SelfPlay(slow_eval, n_parallel=3, sims=12, temp_moves=8, opening_random_plies=4,
                  seed=3, continuous=True, streams=2)
    replay = rs.Replay(100_000)
    total = 0
    for _ in range(2):
        n, stats = sp.play_games(3, replay, show_progress=False)
        assert stats.games >= 3
        assert stats.white_wins + stats.black_wins + stats.draws == stats.games
        assert n > 0 and stats.total_plies > 0 and 0.0 < stats.wave_fill <= 1.0
        total += n
    assert replay.size() == total
    assert len(sp._forests) == 2
    assert state["max"] == 2

def test_stream_errors_reach_the_caller():
    def broken(x):
        raise RuntimeError("tarmoq ishdan chiqdi")
    sp = SelfPlay(broken, n_parallel=2, sims=4, seed=1, continuous=True, streams=2)
    with pytest.raises(RuntimeError, match="tarmoq ishdan chiqdi"):
        sp.play_games(2, rs.Replay(1000), show_progress=False)

def test_streams_need_continuous_mode():
    sp = SelfPlay(mock_eval, n_parallel=2, sims=4, seed=1, streams=3)
    assert sp.streams == 1
    with pytest.raises(ValueError, match="streams"):
        SelfPlay(mock_eval, streams=0)
