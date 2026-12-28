from __future__ import annotations

import chess
import pytest
import numpy as np
from chess_engine import ACTION_SIZE, INPUT_SIZE, GameState

def test_initial_position():
    st = GameState()
    assert st.encode().shape == (INPUT_SIZE,)
    assert len(st.legal_actions()) == 20
    assert st.player == 1

def test_action_roundtrip_fuzz():
    rng = np.random.default_rng(0)
    total = 0
    for _g in range(200):
        st = GameState()
        while True:
            winner, _ = st.status()
            if winner is not None:
                break
            legal = st.legal_moves()
            flip = st.board.turn == chess.BLACK
            seen = set()
            for mv in legal:
                a = st._move_to_action(mv, flip)
                assert 0 <= a < ACTION_SIZE
                assert st.action_to_move(a) == mv, f"roundtrip {mv}->{a}"
                seen.add(a)
            assert len(seen) == len(legal), "collision"
            total += len(legal)
            st.apply_move(legal[int(rng.integers(0, len(legal)))])
    print(f"  roundtrip: {total:,} harakat, 0 xato")

def test_canonical_symmetry():
    bw = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    xw = GameState(bw).encode()
    xb = GameState(bw.mirror()).encode()
    assert np.array_equal(xw, xb)

def test_checkmate():
    b = chess.Board()
    for mv in ["f3", "e5", "g4", "Qh4"]:
        b.push_san(mv)
    assert GameState(b).status()[0] == -1

def test_stalemate():
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert GameState(b).status()[0] == 0

def test_promotion():
    b = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    st = GameState(b)
    moves = [st.action_to_move(a) for a in st.legal_actions()]
    promos = sorted({m.promotion for m in moves if m.promotion})
    assert chess.QUEEN in promos

if __name__ == "__main__":
    import sys

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"OK   {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} test o'tdi")
    sys.exit(1 if failed else 0)

def test_action_to_move_returns_none_out_of_board():
    st = GameState()
    assert st.action_to_move(4671) is None
    assert st.action_to_move(ACTION_SIZE) is None
    assert st.action_to_move(-1) is None
    assert st.action_to_move(10**6) is None
    legal = st.legal_actions()
    assert st.action_to_move(legal[0]) in st.legal_moves()

def test_apply_rejects_undecodable_action():
    st = GameState()
    with pytest.raises(ValueError):
        st.apply(4671)

def test_python_and_rust_agree_on_undecodable_actions():
    import chess_engine_rs as rs
    st = GameState()
    g = rs.GameState()
    py_legal = set(st.legal_actions())
    rs_legal = {int(a) for a in g.legal_actions()}
    assert py_legal == rs_legal
    for action in (4671, 4000, 123):
        if action in py_legal:
            continue
        assert st.action_to_move(action) is None or st.action_to_move(action) not in st.legal_moves()

def test_repr_shows_board():
    text = str(GameState())
    assert text.count("\n") == 7
    assert "r n b q k b n r" in text

def test_encode_accepts_repetition_override():
    st = GameState()
    base = st.encode()
    over = st.encode(rep_override=(True, True))
    import chess_engine_rs as rs
    off = 64 * rs.sq_features()
    assert base[off + 5] == 0.0 and base[off + 6] == 0.0
    assert over[off + 5] == 1.0 and over[off + 6] == 1.0
    diff = np.flatnonzero(np.abs(base - over) > 0)
    assert set(diff.tolist()) == {off + 5, off + 6}

def test_encode_skips_unparseable_history_entries():
    st = GameState()
    st.fen_history = ["bu-fen-emas", chess.Board().fen()]
    x = st.encode()
    assert x.shape == (INPUT_SIZE,)
    assert np.isfinite(x).all()

def test_history_is_rebuilt_from_move_stack():
    b = chess.Board()
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        b.push_uci(uci)
    st = GameState(b)
    assert len(st.fen_history) == 4
    assert st.fen_history[0] == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
