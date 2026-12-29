use crate::chess::attacks::pawn_attacks;
use crate::chess::board::{Board, CastlingRights};
use crate::chess::zobrist::{castling_key, ep_file_key, side_key};
use crate::chess::types::{Color, File, Piece, PieceType, Rank, Square};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveFlag {
    Normal,
    DoublePush,
    EnPassant,
    Castle,
    Promotion(PieceType),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    pub flag: MoveFlag,
}

impl Move {
    pub fn new(from: Square, to: Square, flag: MoveFlag) -> Move {
        Move { from, to, flag }
    }

    pub fn normal(from: Square, to: Square) -> Move {
        Move {
            from,
            to,
            flag: MoveFlag::Normal,
        }
    }

    pub fn promotion(self) -> Option<PieceType> {
        match self.flag {
            MoveFlag::Promotion(pt) => Some(pt),
            _ => None,
        }
    }

    pub fn to_uci(self) -> String {
        let mut s = format!("{}{}", self.from, self.to);
        if let MoveFlag::Promotion(pt) = self.flag {
            s.push(pt.to_char());
        }
        s
    }
}

#[derive(Debug, Clone)]
pub struct Undo {
    pub captured: Option<Piece>,
    pub captured_square: Option<Square>,
    pub prev_castling: CastlingRights,
    pub prev_ep: Option<Square>,
    pub prev_halfmove: u32,
    pub moved_piece: Piece,
}

impl Board {
    pub(crate) fn has_legal_ep(&self, ep_sq: Square, capturer: Color, captured_sq: Square) -> bool {
        let mover = capturer.opposite();
        let candidates = pawn_attacks(mover, ep_sq) & self.piece_bb(capturer, PieceType::Pawn);
        let mut c = candidates;
        while let Some(from) = c.pop_lsb() {
            let mut b = self.clone();
            b.remove_piece(from);
            b.remove_piece(captured_sq);
            b.put_piece(ep_sq, Piece::new(capturer, PieceType::Pawn));
            let king_bb = b.piece_bb(capturer, PieceType::King);
            if king_bb.is_empty() {
                return true;
            }
            let ksq = king_bb.lsb().unwrap();
            if !b.is_attacked_by(ksq, mover) {
                return true;
            }
        }
        false
    }

    pub fn make_move(&mut self, mv: Move) -> Undo {
        let us = self.turn;
        let them = us.opposite();
        let moved = self.piece_at(mv.from).expect("from bo'sh");
        let undo = Undo {
            captured: None,
            captured_square: None,
            prev_castling: self.castling,
            prev_ep: self.ep_square,
            prev_halfmove: self.halfmove_clock,
            moved_piece: moved,
        };
        let mut undo = undo;
        let is_pawn = moved.piece_type == PieceType::Pawn;
        let mut reset_halfmove = is_pawn;
        let old_ep = self.ep_square;
        self.ep_square = None;
        match mv.flag {
            MoveFlag::Normal | MoveFlag::DoublePush => {
                if let Some(cap) = self.piece_at(mv.to) {
                    undo.captured = Some(cap);
                    undo.captured_square = Some(mv.to);
                    self.remove_piece(mv.to);
                    reset_halfmove = true;
                }
                self.remove_piece(mv.from);
                self.put_piece(mv.to, moved);
                if mv.flag == MoveFlag::DoublePush {
                    let ep_rank = (mv.from.rank().0 + mv.to.rank().0) / 2;
                    let ep_sq = Square::from_coords(mv.from.file(), Rank(ep_rank));
                    if self.has_legal_ep(ep_sq, them, mv.to) {
                        self.ep_square = Some(ep_sq);
                    }
                }
            }
            MoveFlag::EnPassant => {
                self.remove_piece(mv.from);
                self.put_piece(mv.to, moved);
                let cap_sq = Square::from_coords(mv.to.file(), mv.from.rank());
                let cap = self.piece_at(cap_sq).expect("en passant piyoda yo'q");
                undo.captured = Some(cap);
                undo.captured_square = Some(cap_sq);
                self.remove_piece(cap_sq);
                reset_halfmove = true;
                let _ = old_ep;
            }
            MoveFlag::Castle => {
                self.remove_piece(mv.from);
                self.put_piece(mv.to, moved);
                let (rook_from, rook_to) = castle_rook_squares(mv.to);
                let rook = self.remove_piece(rook_from).expect("rok rux yo'q");
                self.put_piece(rook_to, rook);
            }
            MoveFlag::Promotion(promo_pt) => {
                if let Some(cap) = self.piece_at(mv.to) {
                    undo.captured = Some(cap);
                    undo.captured_square = Some(mv.to);
                    self.remove_piece(mv.to);
                }
                self.remove_piece(mv.from);
                self.put_piece(mv.to, Piece::new(us, promo_pt));
                reset_halfmove = true;
            }
        }
        self.update_castling_rights(mv.from, mv.to, moved, them);
        if self.castling.0 != undo.prev_castling.0 {
            self.zobrist ^= castling_key(undo.prev_castling.0);
            self.zobrist ^= castling_key(self.castling.0);
        }
        if let Some(old_ep) = undo.prev_ep {
            self.zobrist ^= ep_file_key(old_ep.file());
        }
        if let Some(new_ep) = self.ep_square {
            self.zobrist ^= ep_file_key(new_ep.file());
        }
        self.zobrist ^= side_key();
        if reset_halfmove {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
        if us == Color::Black {
            self.fullmove_number += 1;
        }
        self.turn = them;
        undo
    }

    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        let us = self.turn.opposite();
        let new_castling_mask = self.castling.0;
        let new_ep = self.ep_square;
        self.zobrist ^= side_key();
        if undo.prev_castling.0 != new_castling_mask {
            self.zobrist ^= castling_key(new_castling_mask);
            self.zobrist ^= castling_key(undo.prev_castling.0);
        }
        if let Some(new_ep_sq) = new_ep {
            self.zobrist ^= ep_file_key(new_ep_sq.file());
        }
        if let Some(old_ep) = undo.prev_ep {
            self.zobrist ^= ep_file_key(old_ep.file());
        }
        self.turn = us;
        if us == Color::Black {
            self.fullmove_number -= 1;
        }
        self.castling = undo.prev_castling;
        self.ep_square = undo.prev_ep;
        self.halfmove_clock = undo.prev_halfmove;
        match mv.flag {
            MoveFlag::Normal | MoveFlag::DoublePush => {
                let moved = self.remove_piece(mv.to).expect("to bo'sh (unmake)");
                self.put_piece(mv.from, moved);
                if let (Some(cap), Some(sq)) = (undo.captured, undo.captured_square) {
                    self.put_piece(sq, cap);
                }
            }
            MoveFlag::EnPassant => {
                let moved = self.remove_piece(mv.to).expect("ep to bo'sh");
                self.put_piece(mv.from, moved);
                if let (Some(cap), Some(sq)) = (undo.captured, undo.captured_square) {
                    self.put_piece(sq, cap);
                }
            }
            MoveFlag::Castle => {
                let king = self.remove_piece(mv.to).expect("rok shoh yo'q");
                self.put_piece(mv.from, king);
                let (rook_from, rook_to) = castle_rook_squares(mv.to);
                let rook = self.remove_piece(rook_to).expect("rok rux yo'q (unmake)");
                self.put_piece(rook_from, rook);
            }
            MoveFlag::Promotion(_) => {
                self.remove_piece(mv.to);
                self.put_piece(mv.from, undo.moved_piece);
                if let (Some(cap), Some(sq)) = (undo.captured, undo.captured_square) {
                    self.put_piece(sq, cap);
                }
            }
        }
    }

    fn update_castling_rights(&mut self, from: Square, to: Square, moved: Piece, _them: Color) {
        if moved.piece_type == PieceType::King {
            self.castling.remove(CastlingRights::king_side(moved.color));
            self.castling
                .remove(CastlingRights::queen_side(moved.color));
        }
        let a1 = Square::from_coords(File(0), Rank(0));
        let h1 = Square::from_coords(File(7), Rank(0));
        let a8 = Square::from_coords(File(0), Rank(7));
        let h8 = Square::from_coords(File(7), Rank(7));
        for sq in [from, to] {
            if sq == a1 {
                self.castling.remove(CastlingRights::WHITE_QUEEN);
            }
            if sq == h1 {
                self.castling.remove(CastlingRights::WHITE_KING);
            }
            if sq == a8 {
                self.castling.remove(CastlingRights::BLACK_QUEEN);
            }
            if sq == h8 {
                self.castling.remove(CastlingRights::BLACK_KING);
            }
        }
    }
}

fn castle_rook_squares(king_to: Square) -> (Square, Square) {
    let rank = king_to.rank();
    if king_to.file().0 == 6 {
        (
            Square::from_coords(File(7), rank),
            Square::from_coords(File(5), rank),
        )
    } else {
        (
            Square::from_coords(File(0), rank),
            Square::from_coords(File(3), rank),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_uci_includes_piece_letter() {
        let from = Square::from_str("a7").unwrap();
        let to = Square::from_str("a8").unwrap();
        for (pt, ch) in [
            (PieceType::Queen, 'q'),
            (PieceType::Rook, 'r'),
            (PieceType::Bishop, 'b'),
            (PieceType::Knight, 'n'),
        ] {
            let mv = Move::new(from, to, MoveFlag::Promotion(pt));
            assert_eq!(mv.to_uci(), format!("a7a8{}", ch));
            assert_eq!(mv.promotion(), Some(pt));
        }
        let plain = Move::normal(from, to);
        assert_eq!(plain.to_uci(), "a7a8");
        assert_eq!(plain.promotion(), None);
    }

    #[test]
    fn make_unmake_roundtrip() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        ];
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            let mut b = board.clone();
            let mv = Move::new(
                Square::from_str("e2").unwrap(),
                Square::from_str("e4").unwrap(),
                MoveFlag::DoublePush,
            );
            let undo = b.make_move(mv);
            assert_ne!(b.to_fen(), board.to_fen());
            b.unmake_move(mv, undo);
            assert_eq!(b.to_fen(), board.to_fen(), "make/unmake xato: {}", fen);
        }
    }

    #[test]
    fn capture_roundtrip() {
        let board = Board::from_fen("7k/8/8/3p4/4P3/8/8/7K w - - 0 1").unwrap();
        let mut b = board.clone();
        let mv = Move::normal(
            Square::from_str("e4").unwrap(),
            Square::from_str("d5").unwrap(),
        );
        let undo = b.make_move(mv);
        assert_eq!(b.all.count(), 3);
        b.unmake_move(mv, undo);
        assert_eq!(b.to_fen(), board.to_fen());
        assert_eq!(b.all.count(), 4);
    }

    #[test]
    fn castle_roundtrip() {
        let board = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let mut b = board.clone();
        let mv = Move::new(
            Square::from_str("e1").unwrap(),
            Square::from_str("g1").unwrap(),
            MoveFlag::Castle,
        );
        let undo = b.make_move(mv);
        assert_eq!(
            b.piece_at(Square::from_str("g1").unwrap()),
            Some(Piece::new(Color::White, PieceType::King))
        );
        assert_eq!(
            b.piece_at(Square::from_str("f1").unwrap()),
            Some(Piece::new(Color::White, PieceType::Rook))
        );
        b.unmake_move(mv, undo);
        assert_eq!(b.to_fen(), board.to_fen());
    }

    #[test]
    fn en_passant_roundtrip() {
        let board = Board::from_fen("7k/3p4/8/4P3/8/8/8/7K b - - 0 1").unwrap();
        let mut b = board.clone();
        let dp = Move::new(
            Square::from_str("d7").unwrap(),
            Square::from_str("d5").unwrap(),
            MoveFlag::DoublePush,
        );
        let u1 = b.make_move(dp);
        assert_eq!(b.ep_square, Some(Square::from_str("d6").unwrap()));
        let ep = Move::new(
            Square::from_str("e5").unwrap(),
            Square::from_str("d6").unwrap(),
            MoveFlag::EnPassant,
        );
        let u2 = b.make_move(ep);
        assert_eq!(b.all.count(), 3);
        assert!(b.piece_at(Square::from_str("d5").unwrap()).is_none());
        b.unmake_move(ep, u2);
        b.unmake_move(dp, u1);
        assert_eq!(b.to_fen(), board.to_fen());
    }

    #[test]
    fn promotion_roundtrip() {
        let board = Board::from_fen("8/P7/8/8/8/8/8/k6K w - - 0 1").unwrap();
        let mut b = board.clone();
        let mv = Move::new(
            Square::from_str("a7").unwrap(),
            Square::from_str("a8").unwrap(),
            MoveFlag::Promotion(PieceType::Queen),
        );
        let undo = b.make_move(mv);
        assert_eq!(
            b.piece_at(Square::from_str("a8").unwrap()),
            Some(Piece::new(Color::White, PieceType::Queen))
        );
        b.unmake_move(mv, undo);
        assert_eq!(b.to_fen(), board.to_fen());
    }
}
