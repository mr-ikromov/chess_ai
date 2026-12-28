from __future__ import annotations

import chess
import numpy as np

NUM_SQUARES: int = 64
HISTORY_STEPS: int = 8
SQ_FEATURES: int = 13 + 12 * HISTORY_STEPS
GLOBAL_FEATURES: int = 8
INPUT_SIZE: int = NUM_SQUARES * SQ_FEATURES + GLOBAL_FEATURES
ACTION_SIZE: int = NUM_SQUARES * 73

MAX_PLIES: int = 512

_PIECE_IDX = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

_QUEEN_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
_KNIGHT_DIRS = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
_UNDER_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
_UNDER_DC = [0, -1, 1]

def _rc(square: int) -> tuple[int, int]:
    return chess.square_rank(square), chess.square_file(square)

def _sq(rank: int, file: int) -> int:
    return chess.square(file, rank)

def _move_to_plane(frm: int, to: int, promotion: int | None) -> int:
    fr, fc = _rc(frm)
    tr, tc = _rc(to)
    dr, dc = tr - fr, tc - fc
    if promotion is not None and promotion in _UNDER_PIECES:
        di = _UNDER_DC.index(dc)
        pi = _UNDER_PIECES.index(promotion)
        return 56 + 8 + di * 3 + pi
    if (dr, dc) in _KNIGHT_DIRS:
        return 56 + _KNIGHT_DIRS.index((dr, dc))
    dist = max(abs(dr), abs(dc))
    udr = (dr > 0) - (dr < 0)
    udc = (dc > 0) - (dc < 0)
    dir_idx = _QUEEN_DIRS.index((udr, udc))
    return dir_idx * 7 + (dist - 1)

_QUEEN_MAYBE = "queenmaybe"

def _in_board(rank: int, file: int) -> bool:
    return 0 <= rank < 8 and 0 <= file < 8

def _plane_to_move(frm: int, plane: int) -> tuple[int, int, int | None] | None:
    fr, fc = _rc(frm)
    if plane < 56:
        dir_idx = plane // 7
        dist = plane % 7 + 1
        dr, dc = _QUEEN_DIRS[dir_idx]
        tr, tc = fr + dr * dist, fc + dc * dist
        if not _in_board(tr, tc):
            return None
        return _sq(tr, tc), None, _QUEEN_MAYBE
    elif plane < 64:
        dr, dc = _KNIGHT_DIRS[plane - 56]
        tr, tc = fr + dr, fc + dc
        if not _in_board(tr, tc):
            return None
        return _sq(tr, tc), None, None
    else:
        idx = plane - 64
        di = idx // 3
        pi = idx % 3
        dc = _UNDER_DC[di]
        tr, tc = fr + 1, fc + dc
        if not _in_board(tr, tc):
            return None
        return _sq(tr, tc), None, _UNDER_PIECES[pi]

class GameState:
    __slots__ = ("board", "fen_history", "key_history")

    def __init__(self, board: chess.Board | None = None) -> None:
        self.board = board if board is not None else chess.Board()
        self.fen_history: list[str] = []
        self.key_history: list = []
        _tmp = self.board.copy()
        self.key_history.append(_tmp._transposition_key())
        while _tmp.move_stack:
            _tmp.pop()
            self.key_history.append(_tmp._transposition_key())
        if board is not None and board.move_stack:
            tmp = board.copy()
            fens = []
            while tmp.move_stack and len(fens) < 8:
                tmp.pop()
                fens.append(tmp.fen())
            self.fen_history = fens

    def clone(self) -> GameState:
        st = GameState.__new__(GameState)
        st.board = self.board.copy(stack=False)
        st.fen_history = list(self.fen_history)
        st.key_history = list(self.key_history)
        return st

    @property
    def player(self) -> int:
        return 1 if self.board.turn == chess.WHITE else -1

    @property
    def ply(self) -> int:
        return self.board.ply()

    def _canon_board(self) -> chess.Board:
        if self.board.turn == chess.WHITE:
            return self.board
        return self.board.mirror()

    def legal_moves(self) -> list[chess.Move]:
        return list(self.board.legal_moves)

    def legal_actions(self) -> list[int]:
        flip = self.board.turn == chess.BLACK
        out = []
        for mv in self.board.legal_moves:
            out.append(self._move_to_action(mv, flip))
        return out

    def _move_to_action(self, mv: chess.Move, flip: bool) -> int:
        frm, to = mv.from_square, mv.to_square
        promo = mv.promotion
        if flip:
            frm = chess.square_mirror(frm)
            to = chess.square_mirror(to)
        plane = _move_to_plane(frm, to, promo)
        return frm * 73 + plane

    def action_to_move(self, action: int) -> chess.Move | None:
        if not 0 <= action < ACTION_SIZE:
            return None
        frm = action // 73
        plane = action % 73
        decoded = _plane_to_move(frm, plane)
        if decoded is None:
            return None
        to, _, promo = decoded
        flip = self.board.turn == chess.BLACK
        real_from = chess.square_mirror(frm) if flip else frm
        real_to = chess.square_mirror(to) if flip else to
        if promo == _QUEEN_MAYBE:
            piece = self.board.piece_at(real_from)
            tr = chess.square_rank(real_to)
            if piece and piece.piece_type == chess.PAWN and tr in (0, 7):
                promo = chess.QUEEN
            else:
                promo = None
        return chess.Move(real_from, real_to, promotion=promo)

    def apply(self, action: int) -> None:
        mv = self.action_to_move(action)
        if mv is None:
            raise ValueError(f"action {action} dekodlanmadi (doiradan tashqari)")
        self.fen_history.insert(0, self.board.fen())
        if len(self.fen_history) > HISTORY_STEPS:
            self.fen_history.pop()
        self.board.push(mv)
        self.key_history.append(self.board._transposition_key())

    def apply_move(self, mv: chess.Move) -> None:
        self.fen_history.insert(0, self.board.fen())
        if len(self.fen_history) > HISTORY_STEPS:
            self.fen_history.pop()
        self.board.push(mv)
        self.key_history.append(self.board._transposition_key())

    def _rep_count(self) -> int:
        cur = self.board._transposition_key()
        return self.key_history.count(cur)

    def status(self) -> tuple[int | None, list[int]]:
        if self.board.is_checkmate():
            return (-self.player, [])
        if (
            self.board.is_stalemate()
            or self.board.is_insufficient_material()
            or self.board.halfmove_clock >= 100
            or self._rep_count() >= 3
            or self.ply >= MAX_PLIES
        ):
            return (0, [])
        return (None, self.legal_actions())

    def winner(self) -> int | None:
        return self.status()[0]

    def encode(self, rep_override: tuple[bool, bool] | None = None) -> np.ndarray:
        b = self._canon_board()
        current_turn = (
            self.board.turn
        )
        feat = np.zeros((NUM_SQUARES, SQ_FEATURES), dtype=np.float32)
        for sq in range(64):
            piece = b.piece_at(sq)
            if piece is None:
                continue
            idx = _PIECE_IDX[piece.piece_type]
            if piece.color == chess.WHITE:
                feat[sq, idx] = 1.0
            else:
                feat[sq, 6 + idx] = 1.0
        if b.ep_square is not None and b.has_legal_en_passant():
            feat[b.ep_square, 12] = 1.0
        for h, hist_fen in enumerate(self.fen_history[:HISTORY_STEPS]):
            try:
                hist_board = chess.Board(hist_fen)
            except Exception:
                continue
            if current_turn == chess.BLACK:
                hist_board = hist_board.mirror()
            hist_offset = 13 + h * 12
            for sq in range(64):
                piece = hist_board.piece_at(sq)
                if piece is None:
                    continue
                idx = _PIECE_IDX[piece.piece_type]
                if piece.color == chess.WHITE:
                    feat[sq, hist_offset + idx] = 1.0
                else:
                    feat[sq, hist_offset + 6 + idx] = 1.0
        if rep_override is not None:
            rep2 = 1.0 if rep_override[0] else 0.0
            rep3 = 1.0 if rep_override[1] else 0.0
        else:
            rep2 = 1.0 if self._rep_count() >= 2 else 0.0
            rep3 = 1.0 if self._rep_count() >= 3 else 0.0
        in_check = 1.0 if self.board.is_check() else 0.0
        glob = np.array(
            [
                1.0 if b.has_kingside_castling_rights(chess.WHITE) else 0.0,
                1.0 if b.has_queenside_castling_rights(chess.WHITE) else 0.0,
                1.0 if b.has_kingside_castling_rights(chess.BLACK) else 0.0,
                1.0 if b.has_queenside_castling_rights(chess.BLACK) else 0.0,
                min(b.halfmove_clock, 100) / 100.0,
                rep2,
                rep3,
                in_check,
            ],
            dtype=np.float32,
        )
        return np.concatenate([feat.reshape(-1), glob])

    def fen(self) -> str:
        return self.board.fen()

    def __str__(self) -> str:
        return str(self.board)
