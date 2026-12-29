use crate::chess::board::Board;
use crate::chess::types::{Color, PieceType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ongoing,
    WhiteWins,
    BlackWins,
    Draw,
}

impl Board {
    #[cfg(test)]
    pub fn is_checkmate(&self) -> bool {
        self.in_check() && self.legal_moves().is_empty()
    }

    #[cfg(test)]
    pub fn is_stalemate(&self) -> bool {
        !self.in_check() && self.legal_moves().is_empty()
    }

    pub fn is_insufficient_material(&self) -> bool {
        for color in [Color::White, Color::Black] {
            if !self.piece_bb(color, PieceType::Pawn).is_empty()
                || !self.piece_bb(color, PieceType::Rook).is_empty()
                || !self.piece_bb(color, PieceType::Queen).is_empty()
            {
                return false;
            }
        }
        let w_knights = self.piece_bb(Color::White, PieceType::Knight).count();
        let b_knights = self.piece_bb(Color::Black, PieceType::Knight).count();
        let w_bishops = self.piece_bb(Color::White, PieceType::Bishop);
        let b_bishops = self.piece_bb(Color::Black, PieceType::Bishop);
        let total_knights = w_knights + b_knights;
        let total_bishops = w_bishops.count() + b_bishops.count();
        if total_knights == 0 && total_bishops == 0 {
            return true;
        }
        if total_bishops == 0 && total_knights == 1 {
            return true;
        }
        if total_knights == 0 && total_bishops >= 1 {
            let mut all_bishops = w_bishops | b_bishops;
            let mut colors = 0u8;
            while let Some(sq) = all_bishops.pop_lsb() {
                let c = (sq.file().0 + sq.rank().0) % 2;
                colors |= 1 << c;
            }
            if colors == 0b01 || colors == 0b10 {
                return true;
            }
        }
        false
    }

    pub fn is_fifty_move_rule(&self) -> bool {
        self.halfmove_clock >= 100
    }

    pub fn outcome(&self) -> Outcome {
        let moves = self.legal_moves();
        if moves.is_empty() {
            if self.in_check() {
                return match self.turn {
                    Color::White => Outcome::BlackWins,
                    Color::Black => Outcome::WhiteWins,
                };
            }
            return Outcome::Draw;
        }
        if self.is_insufficient_material() || self.is_fifty_move_rule() {
            return Outcome::Draw;
        }
        Outcome::Ongoing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkmate_detected() {
        let b = Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
            .unwrap();
        assert!(b.is_checkmate());
        assert_eq!(b.outcome(), Outcome::BlackWins);
    }

    #[test]
    fn stalemate_detected() {
        let b = Board::from_fen("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1").unwrap();
        assert!(b.is_stalemate());
        assert_eq!(b.outcome(), Outcome::Draw);
    }

    #[test]
    fn insufficient_material_cases() {
        assert!(Board::from_fen("8/8/8/4k3/8/4K3/8/8 w - - 0 1")
            .unwrap()
            .is_insufficient_material());
        assert!(Board::from_fen("8/8/8/4k3/8/4K3/8/4N3 w - - 0 1")
            .unwrap()
            .is_insufficient_material());
        assert!(Board::from_fen("8/8/8/4k3/8/4K3/8/4B3 w - - 0 1")
            .unwrap()
            .is_insufficient_material());
        assert!(!Board::from_fen("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1")
            .unwrap()
            .is_insufficient_material());
        assert!(!Board::from_fen("8/8/8/4k3/8/4K3/8/4R3 w - - 0 1")
            .unwrap()
            .is_insufficient_material());
    }

    #[test]
    fn fifty_move() {
        let b = Board::from_fen("8/8/8/4k3/8/4K3/8/4R3 w - - 100 1").unwrap();
        assert!(b.is_fifty_move_rule());
        assert_eq!(b.outcome(), Outcome::Draw);
    }

    #[test]
    fn ongoing() {
        assert_eq!(Board::startpos().outcome(), Outcome::Ongoing);
    }
}
