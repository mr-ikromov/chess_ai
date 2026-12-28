from __future__ import annotations

import chess
import numpy as np
import chess_engine as ce
import chess_engine_rs as rs

SHUFFLE = ["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1"]

def _apply_uci(gs: rs.GameState, board: chess.Board, uci: str) -> None:
    mv = chess.Move.from_uci(uci)
    assert mv in board.legal_moves, f"{uci} legal emas: {board.fen()}"
    board.push(mv)
    want = board.fen().split()[0]
    for a in gs.legal_actions():
        probe = gs.clone()
        probe.apply(a)
        if probe.fen().split()[0] == want:
            gs.apply(a)
            return
    raise AssertionError(f"Rust engine'da {uci} ga mos action topilmadi")

def test_threefold_repetition_matches_python_chess():
    gs = rs.GameState()
    board = chess.Board()
    for m in SHUFFLE:
        _apply_uci(gs, board, m)
    assert gs.is_threefold() is True
    assert gs.winner() == 0
    assert board.is_repetition(3) is True

def test_ep_plane_consistent_across_engines():
    board = chess.Board()
    board.push_uci("e2e4")
    tmp = board.copy()
    fens = [board.fen()]
    while tmp.move_stack and len(fens) < 9:
        tmp.pop()
        fens.append(tmp.fen())
    replay = rs.Replay(1)
    replay.push("selfplay", [(fens, [rs.GameState.from_fen(fens[0]).legal_actions()[0]], [1.0],
                              1, 0.0, 0, False, False)])
    rust_x = replay.batch(0, selfplay=1)["x"][0]
    py_x = ce.GameState(board.copy()).encode()
    assert float(np.abs(rust_x - py_x).max()) == 0.0
    gs = rs.GameState()
    _apply_uci(gs, chess.Board(), "e2e4")
    assert gs.fen().split()[3] == "-", "legal ep yo'q — FEN'da ep kataki bo'lmasligi kerak"

def test_ep_plane_set_when_capture_is_legal():
    board = chess.Board()
    for m in ["e2e4", "a7a6", "e4e5", "d7d5"]:
        board.push_uci(m)
    assert board.has_legal_en_passant()
    gs = rs.GameState.from_fen(board.fen())
    assert gs.fen().split()[3] == "d6"
    py_x = ce.GameState(chess.Board(board.fen())).encode()
    assert np.array_equal(py_x, np.asarray(gs.encode(), dtype=np.float32))

def test_repetition_survives_clone():
    gs = ce.GameState()
    for m in SHUFFLE:
        gs = gs.clone()
        mv = chess.Move.from_uci(m)
        for a in gs.status()[1]:
            if gs.action_to_move(a) == mv:
                gs.apply(a)
                break
    assert gs.status()[0] == 0, "klondan keyin ham 3-takror durang ko'rinishi kerak"

def test_egtb_respects_fifty_move_rule():
    tb = rs.Tablebase.generate_3piece()
    fen = "4k3/8/4K3/8/8/8/4Q3/8 w - - {} 1"
    base = tb.probe_fen(fen.format(0))
    assert base is not None and base[0] == 1
    dtm = base[1]
    edge = 100 - dtm
    assert tb.probe_fen(fen.format(edge)) == (1, dtm), "mat chegarada keladi, yutuq qolishi kerak"
    assert tb.probe_fen(fen.format(edge + 1)) is None, "chegaradan oshsa rad etilishi kerak"

def test_egtb_rejects_castling_and_illegal_positions():
    tb = rs.Tablebase.generate_3piece()
    assert tb.probe_fen("4k3/8/8/8/8/8/8/4K2R w - - 0 1") is not None
    assert tb.probe_fen("4k3/8/8/8/8/8/8/4K2R w K - 0 1") is None
    assert tb.probe_fen("8/8/8/8/8/8/7k/K6R w - - 0 1") is None
