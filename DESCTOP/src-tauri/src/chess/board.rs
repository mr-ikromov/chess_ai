use crate::chess::bitboard::Bitboard;
use crate::chess::types::{Color, File, Piece, PieceType, Rank, Square};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CastlingRights(pub u8);

impl CastlingRights {
    pub const WHITE_KING: u8 = 0b0001;
    pub const WHITE_QUEEN: u8 = 0b0010;
    pub const BLACK_KING: u8 = 0b0100;
    pub const BLACK_QUEEN: u8 = 0b1000;
    pub const NONE: CastlingRights = CastlingRights(0);

    #[inline]
    pub fn has(self, flag: u8) -> bool {
        self.0 & flag != 0
    }

    #[inline]
    pub fn add(&mut self, flag: u8) {
        self.0 |= flag;
    }

    #[inline]
    pub fn remove(&mut self, flag: u8) {
        self.0 &= !flag;
    }

    pub fn king_side(color: Color) -> u8 {
        match color {
            Color::White => Self::WHITE_KING,
            Color::Black => Self::BLACK_KING,
        }
    }

    pub fn queen_side(color: Color) -> u8 {
        match color {
            Color::White => Self::WHITE_QUEEN,
            Color::Black => Self::BLACK_QUEEN,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Board {
    pub pieces: [[Bitboard; 6]; 2],
    pub occupied: [Bitboard; 2],
    pub all: Bitboard,
    pub turn: Color,
    pub castling: CastlingRights,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
    pub mailbox: [Option<Piece>; 64],
    pub zobrist: u64,
}

impl Board {
    pub fn empty() -> Board {
        Board {
            pieces: [[Bitboard::EMPTY; 6]; 2],
            occupied: [Bitboard::EMPTY; 2],
            all: Bitboard::EMPTY,
            turn: Color::White,
            castling: CastlingRights::NONE,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            mailbox: [None; 64],
            zobrist: 0,
        }
    }

    pub fn startpos() -> Board {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap()
    }

    #[inline]
    pub fn piece_bb(&self, color: Color, pt: PieceType) -> Bitboard {
        self.pieces[color.index()][pt.index()]
    }

    pub fn put_piece(&mut self, sq: Square, piece: Piece) {
        let c = piece.color.index();
        let p = piece.piece_type.index();
        self.pieces[c][p].set(sq);
        self.occupied[c].set(sq);
        self.all.set(sq);
        self.mailbox[sq.index()] = Some(piece);
        self.zobrist ^= crate::chess::zobrist::piece_key(piece.color, piece.piece_type, sq);
    }

    pub fn remove_piece(&mut self, sq: Square) -> Option<Piece> {
        let piece = self.mailbox[sq.index()]?;
        let c = piece.color.index();
        let p = piece.piece_type.index();
        self.pieces[c][p].clear(sq);
        self.occupied[c].clear(sq);
        self.all.clear(sq);
        self.mailbox[sq.index()] = None;
        self.zobrist ^= crate::chess::zobrist::piece_key(piece.color, piece.piece_type, sq);
        Some(piece)
    }

    #[inline]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index()]
    }

    #[inline]
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces[color.index()][PieceType::King.index()]
            .lsb()
            .expect("shoh yo'q")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN juda qisqa: {}", fen));
        }
        let mut board = Board::empty();
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        for c in parts[0].chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += (c as u8 - b'0') as i32;
                }
                _ => {
                    let piece =
                        Piece::from_char(c).ok_or_else(|| format!("noto'g'ri dona: {}", c))?;
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err(format!("FEN chegaradan tashqari: {}", fen));
                    }
                    let sq = Square::from_coords(File(file as u8), Rank(rank as u8));
                    board.put_piece(sq, piece);
                    file += 1;
                }
            }
        }
        board.turn = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(format!("noto'g'ri navbat: {}", parts[1])),
        };
        let mut castling = CastlingRights::NONE;
        if parts[2] != "-" {
            for c in parts[2].chars() {
                match c {
                    'K' => castling.add(CastlingRights::WHITE_KING),
                    'Q' => castling.add(CastlingRights::WHITE_QUEEN),
                    'k' => castling.add(CastlingRights::BLACK_KING),
                    'q' => castling.add(CastlingRights::BLACK_QUEEN),
                    _ => return Err(format!("noto'g'ri rokirovka: {}", c)),
                }
            }
        }
        board.castling = castling;
        board.ep_square = if parts[3] == "-" {
            None
        } else {
            Some(
                Square::from_str(parts[3])
                    .ok_or_else(|| format!("noto'g'ri en passant: {}", parts[3]))?,
            )
        };
        for color in [Color::White, Color::Black] {
            let kings = board.pieces[color.index()][PieceType::King.index()].count();
            if kings != 1 {
                return Err(format!(
                    "FEN noto'g'ri: {} shohlar soni {} (1 bo'lishi kerak): {}",
                    if color == Color::White { "oq" } else { "qora" },
                    kings,
                    fen
                ));
            }
        }
        for color in [Color::White, Color::Black] {
            let pawns = board.pieces[color.index()][PieceType::Pawn.index()];
            if (pawns & (Bitboard::rank_bb(Rank(0)) | Bitboard::rank_bb(Rank(7)))).count() > 0 {
                return Err(format!("FEN noto'g'ri: piyoda 1- yoki 8-qatorda: {}", fen));
            }
        }
        board.clean_castling_rights();
        if let Some(ep) = board.ep_square {
            let ep_rank = ep.0 >> 3;
            let ok_rank = match board.turn {
                Color::White => ep_rank == 5,
                Color::Black => ep_rank == 2,
            };
            let captured = if board.turn == Color::White {
                ep.0.checked_sub(8)
            } else {
                ep.0.checked_add(8).filter(|&s| s < 64)
            };
            let legal = match (ok_rank, captured) {
                (true, Some(cs)) => board.has_legal_ep(ep, board.turn, Square(cs)),
                _ => false,
            };
            if !legal {
                board.ep_square = None;
            }
        }
        board.halfmove_clock = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        board.fullmove_number = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        let them = board.turn.opposite();
        if board.is_attacked_by(board.king_square(them), board.turn) {
            return Err(format!(
                "FEN noto'g'ri: yurmaydigan tomon shax ostida: {}",
                fen
            ));
        }
        board.recompute_zobrist();
        Ok(board)
    }

    fn clean_castling_rights(&mut self) {
        for color in [Color::White, Color::Black] {
            let rank = if color == Color::White { 0 } else { 7 };
            let king_home = Square::from_coords(File(4), Rank(rank));
            let king_ok = self.piece_at(king_home) == Some(Piece::new(color, PieceType::King));
            let rook_at = |file: u8| -> bool {
                self.piece_at(Square::from_coords(File(file), Rank(rank)))
                    == Some(Piece::new(color, PieceType::Rook))
            };
            let (king_rook, queen_rook) = (rook_at(7), rook_at(0));
            if !king_ok || !king_rook {
                self.castling.remove(CastlingRights::king_side(color));
            }
            if !king_ok || !queen_rook {
                self.castling.remove(CastlingRights::queen_side(color));
            }
        }
    }

    #[cfg(test)]
    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let sq = Square::from_coords(File(file), Rank(rank));
                if let Some(piece) = self.piece_at(sq) {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(piece.to_char());
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.turn == Color::White { 'w' } else { 'b' });
        s.push(' ');
        if self.castling.0 == 0 {
            s.push('-');
        } else {
            if self.castling.has(CastlingRights::WHITE_KING) {
                s.push('K');
            }
            if self.castling.has(CastlingRights::WHITE_QUEEN) {
                s.push('Q');
            }
            if self.castling.has(CastlingRights::BLACK_KING) {
                s.push('k');
            }
            if self.castling.has(CastlingRights::BLACK_QUEEN) {
                s.push('q');
            }
        }
        s.push(' ');
        match self.ep_square {
            Some(sq) => s.push_str(&sq.to_string()),
            None => s.push('-'),
        }
        s.push_str(&format!(
            " {} {}",
            self.halfmove_clock, self.fullmove_number
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_fen_reports_each_malformed_field() {
        let cases: &[(&str, &str)] = &[
            (
                "rnbqkbnrr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "chegaradan",
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
                "navbat",
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQxq - 0 1",
                "rokirovka",
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq zz 0 1",
                "en passant",
            ),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "juda qisqa"),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNZ w KQkq - 0 1",
                "dona",
            ),
        ];
        for &(fen, needle) in cases {
            let err = Board::from_fen(fen).expect_err(&format!("qabul qilindi: {fen}"));
            assert!(
                err.contains(needle),
                "xato xabari '{needle}' ni o'z ichiga olmadi: {err}"
            );
        }
    }

    #[test]
    fn from_fen_clears_ep_square_on_wrong_rank() {
        let b = Board::from_fen("4k3/8/8/8/4Pp2/8/8/4K3 b - e4 0 1").unwrap();
        assert_eq!(b.ep_square, None, "noto'g'ri qatordagi ep tozalanmadi");
        let ok = Board::from_fen("4k3/8/8/8/4Pp2/8/8/4K3 b - e3 0 1").unwrap();
        assert!(ok.ep_square.is_some(), "qonuniy ep tozalanib ketdi");
    }

    #[test]
    fn from_fen_rejects_side_not_to_move_in_check() {
        for fen in [
            "8/8/8/8/8/8/7k/K6R w - - 0 1",
            "8/8/8/8/8/8/1K6/k1R5 b - - 0 1",
            "8/8/8/8/8/8/4k3/R3K3 b - - 0 1",
        ] {
            assert!(
                Board::from_fen(fen).is_err(),
                "noqonuniy FEN qabul qilindi: {fen}"
            );
        }
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "8/8/8/4k3/8/8/8/R3K3 w - - 0 1",
            "8/8/8/8/8/4k3/8/R3K3 b - - 0 1",
        ] {
            assert!(
                Board::from_fen(fen).is_ok(),
                "qonuniy FEN rad etildi: {fen}"
            );
        }
    }

    #[test]
    fn startpos_fen_roundtrip() {
        let b = Board::startpos();
        assert_eq!(
            b.to_fen(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        );
    }

    #[test]
    fn piece_counts() {
        let b = Board::startpos();
        assert_eq!(b.all.count(), 32);
        assert_eq!(b.piece_bb(Color::White, PieceType::Pawn).count(), 8);
        assert_eq!(b.piece_bb(Color::Black, PieceType::King).count(), 1);
    }

    #[test]
    fn piece_at_works() {
        let b = Board::startpos();
        let e1 = Square::from_str("e1").unwrap();
        assert_eq!(
            b.piece_at(e1),
            Some(Piece::new(Color::White, PieceType::King))
        );
        let e8 = Square::from_str("e8").unwrap();
        assert_eq!(
            b.piece_at(e8),
            Some(Piece::new(Color::Black, PieceType::King))
        );
        let e4 = Square::from_str("e4").unwrap();
        assert_eq!(b.piece_at(e4), None);
    }

    #[test]
    fn complex_fen_roundtrip() {
        let fens = [
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "8/8/8/4k3/8/4K3/8/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(b.to_fen(), fen, "FEN round-trip xato: {}", fen);
        }
    }

    #[test]
    fn king_square_correct() {
        let b = Board::startpos();
        assert_eq!(b.king_square(Color::White).to_string(), "e1");
        assert_eq!(b.king_square(Color::Black).to_string(), "e8");
    }
}
