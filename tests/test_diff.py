from __future__ import annotations

import sys
import numpy as np
import chess_engine as py
import chess_engine_rs as rs

def run_diff(n_games: int, seed: int = 0) -> tuple[int, dict]:
    rng = np.random.default_rng(seed)
    total = 0
    fails = {"actions": 0, "encode": 0, "winner": 0, "fen": 0}
    for _ in range(n_games):
        p, r = py.GameState(), rs.GameState()
        while True:
            if sorted(p.legal_actions()) != sorted(int(a) for a in r.legal_actions()):
                fails["actions"] += 1
                break
            if not np.array_equal(p.encode(), np.asarray(r.encode(), dtype=np.float32)):
                fails["encode"] += 1
                break
            if p.winner() != r.winner():
                fails["winner"] += 1
                break
            if p.fen().split()[:4] != r.fen().split()[:4]:
                fails["fen"] += 1
                break
            total += 1
            w, acts = p.status()
            if w is not None:
                break
            a = int(acts[int(rng.integers(0, len(acts)))])
            p.apply(a)
            r.apply(a)
        if sum(fails.values()) > 3:
            break
    return total, fails

def test_engines_are_bit_identical():
    total, fails = run_diff(n_games=12)
    assert total > 500, f"juda kam pozitsiya tekshirildi: {total}"
    assert sum(fails.values()) == 0, f"Rust va Python farq qiladi: {fails}"

def test_dimensions_match_between_engines():
    assert rs.input_size() == py.INPUT_SIZE
    assert rs.action_size() == py.ACTION_SIZE
    assert rs.sq_features() == py.SQ_FEATURES
    assert rs.global_features() == py.GLOBAL_FEATURES
    assert rs.max_plies() == py.MAX_PLIES

def test_fen_ep_normalisation_matches():
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    r = rs.GameState.from_fen(fen)
    p = py.GameState(py.chess.Board(fen))
    assert r.fen().split()[3] == "-"
    assert np.array_equal(p.encode(), np.asarray(r.encode(), dtype=np.float32))

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    total, fails = run_diff(n)
    print(f"Tekshirildi: {total:,} pozitsiya, farqlar: {fails}")
    ok = sum(fails.values()) == 0
    print("O'TDI — Rust == Python (bit-aniq)" if ok else "FARQ BOR!")
    sys.exit(0 if ok else 1)
