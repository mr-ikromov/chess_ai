use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub fn opposite(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn forward(self) -> i8 {
        match self {
            Color::White => 1,
            Color::Black => -1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    pub const ALL: [PieceType; 6] = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];

    pub fn to_char(self) -> char {
        match self {
            PieceType::Pawn => 'p',
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            PieceType::Queen => 'q',
            PieceType::King => 'k',
        }
    }

    pub fn from_char(c: char) -> Option<PieceType> {
        match c.to_ascii_lowercase() {
            'p' => Some(PieceType::Pawn),
            'n' => Some(PieceType::Knight),
            'b' => Some(PieceType::Bishop),
            'r' => Some(PieceType::Rook),
            'q' => Some(PieceType::Queen),
            'k' => Some(PieceType::King),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub color: Color,
    pub piece_type: PieceType,
}

impl Piece {
    #[inline]
    pub fn new(color: Color, piece_type: PieceType) -> Piece {
        Piece { color, piece_type }
    }

    pub fn to_char(self) -> char {
        let c = self.piece_type.to_char();
        match self.color {
            Color::White => c.to_ascii_uppercase(),
            Color::Black => c,
        }
    }

    pub fn from_char(c: char) -> Option<Piece> {
        let pt = PieceType::from_char(c)?;
        let color = if c.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        Some(Piece::new(color, pt))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct File(pub u8);

impl File {
    #[inline]
    pub fn to_char(self) -> char {
        (b'a' + self.0) as char
    }

    pub fn from_char(c: char) -> Option<File> {
        if ('a'..='h').contains(&c) {
            Some(File(c as u8 - b'a'))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rank(pub u8);

impl Rank {
    #[inline]
    pub fn to_char(self) -> char {
        (b'1' + self.0) as char
    }

    pub fn from_char(c: char) -> Option<Rank> {
        if ('1'..='8').contains(&c) {
            Some(Rank(c as u8 - b'1'))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Square(pub u8);

impl Square {
    #[inline]
    pub fn new(index: u8) -> Square {
        debug_assert!(index < 64);
        Square(index)
    }

    #[inline]
    pub fn from_coords(file: File, rank: Rank) -> Square {
        Square(rank.0 * 8 + file.0)
    }

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub fn file(self) -> File {
        File(self.0 & 7)
    }

    #[inline]
    pub fn rank(self) -> Rank {
        Rank(self.0 >> 3)
    }

    #[inline]
    pub fn flip_vertical(self) -> Square {
        Square(self.0 ^ 56)
    }

    #[inline]
    pub fn offset(self, file_delta: i8, rank_delta: i8) -> Option<Square> {
        let f = self.file().0 as i8 + file_delta;
        let r = self.rank().0 as i8 + rank_delta;
        if (0..8).contains(&f) && (0..8).contains(&r) {
            Some(Square((r as u8) * 8 + f as u8))
        } else {
            None
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Square> {
        let mut ch = s.chars();
        let f = File::from_char(ch.next()?)?;
        let r = Rank::from_char(ch.next()?)?;
        if ch.next().is_some() {
            return None;
        }
        Some(Square::from_coords(f, r))
    }

    pub const ALL: SquareIter = SquareIter { current: 0 };
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", self.file().to_char(), self.rank().to_char())
    }
}

pub struct SquareIter {
    current: u8,
}

impl Iterator for SquareIter {
    type Item = Square;

    fn next(&mut self) -> Option<Square> {
        if self.current < 64 {
            let s = Square(self.current);
            self.current += 1;
            Some(s)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_coords() {
        assert_eq!(Square::from_str("a1").unwrap().index(), 0);
        assert_eq!(Square::from_str("h1").unwrap().index(), 7);
        assert_eq!(Square::from_str("a8").unwrap().index(), 56);
        assert_eq!(Square::from_str("h8").unwrap().index(), 63);
        assert_eq!(Square::from_str("e4").unwrap().to_string(), "e4");
    }

    #[test]
    fn flips() {
        let a1 = Square::from_str("a1").unwrap();
        assert_eq!(a1.flip_vertical().to_string(), "a8");
    }

    #[test]
    fn piece_char_roundtrip_and_rejection() {
        for pt in PieceType::ALL {
            assert_eq!(PieceType::from_char(pt.to_char()), Some(pt));
            assert_eq!(
                PieceType::from_char(pt.to_char().to_ascii_uppercase()),
                Some(pt)
            );
        }
        for bad in ['x', '1', ' ', 'z'] {
            assert!(PieceType::from_char(bad).is_none(), "{} qabul qilindi", bad);
        }
        let wk = Piece::new(Color::White, PieceType::King);
        assert_eq!(wk.to_char(), 'K');
        assert_eq!(Piece::from_char('K'), Some(wk));
        assert_eq!(
            Piece::from_char('k'),
            Some(Piece::new(Color::Black, PieceType::King))
        );
        assert!(Piece::from_char('?').is_none());
    }

    #[test]
    fn file_and_rank_chars() {
        assert_eq!(File(7).to_char(), 'h');
        assert_eq!(File::from_char('a'), Some(File(0)));
        assert!(File::from_char('i').is_none());
        assert_eq!(Rank(7).to_char(), '8');
        assert_eq!(Rank::from_char('1'), Some(Rank(0)));
        assert!(Rank::from_char('9').is_none());
    }

    #[test]
    fn square_from_str_rejects_malformed_input() {
        assert!(Square::from_str("").is_none());
        assert!(Square::from_str("a").is_none());
        assert!(Square::from_str("a11").is_none());
        assert!(Square::from_str("i1").is_none());
        assert!(Square::from_str("a9").is_none());
    }

    #[test]
    fn color_helpers() {
        assert_eq!(Color::White.opposite(), Color::Black);
        assert_eq!(Color::Black.opposite(), Color::White);
        assert_eq!(Color::White.index(), 0);
        assert_eq!(Color::Black.index(), 1);
        assert_eq!(Color::White.forward(), 1);
        assert_eq!(Color::Black.forward(), -1);
    }

    #[test]
    fn offset_bounds() {
        let a1 = Square::from_str("a1").unwrap();
        assert!(a1.offset(-1, 0).is_none());
        assert_eq!(a1.offset(1, 1).unwrap().to_string(), "b2");
    }
}
