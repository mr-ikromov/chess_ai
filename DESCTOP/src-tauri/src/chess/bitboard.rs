use std::fmt;
use crate::chess::types::{Rank, Square};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Bitboard = Bitboard(0);

    #[inline]
    pub fn from_square(sq: Square) -> Bitboard {
        Bitboard(1u64 << sq.0)
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub fn contains(self, sq: Square) -> bool {
        (self.0 >> sq.0) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, sq: Square) {
        self.0 |= 1u64 << sq.0;
    }

    #[inline]
    pub fn clear(&mut self, sq: Square) {
        self.0 &= !(1u64 << sq.0);
    }

    #[inline]
    pub fn lsb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square(self.0.trailing_zeros() as u8))
        }
    }

    #[inline]
    pub fn pop_lsb(&mut self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            let sq = Square(self.0.trailing_zeros() as u8);
            self.0 &= self.0 - 1;
            Some(sq)
        }
    }

    pub fn rank_bb(rank: Rank) -> Bitboard {
        Bitboard(0xFFu64 << (rank.0 * 8))
    }
}

impl std::ops::BitOr for Bitboard {
    type Output = Bitboard;

    #[inline]
    fn bitor(self, rhs: Bitboard) -> Bitboard {
        Bitboard(self.0 | rhs.0)
    }
}

impl std::ops::BitAnd for Bitboard {
    type Output = Bitboard;

    #[inline]
    fn bitand(self, rhs: Bitboard) -> Bitboard {
        Bitboard(self.0 & rhs.0)
    }
}

impl std::ops::BitXor for Bitboard {
    type Output = Bitboard;

    #[inline]
    fn bitxor(self, rhs: Bitboard) -> Bitboard {
        Bitboard(self.0 ^ rhs.0)
    }
}

impl std::ops::Not for Bitboard {
    type Output = Bitboard;

    #[inline]
    fn not(self) -> Bitboard {
        Bitboard(!self.0)
    }
}

impl std::ops::BitOrAssign for Bitboard {
    #[inline]
    fn bitor_assign(&mut self, rhs: Bitboard) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAndAssign for Bitboard {
    #[inline]
    fn bitand_assign(&mut self, rhs: Bitboard) {
        self.0 &= rhs.0;
    }
}

impl std::ops::BitXorAssign for Bitboard {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Bitboard) {
        self.0 ^= rhs.0;
    }
}

impl Iterator for Bitboard {
    type Item = Square;

    #[inline]
    fn next(&mut self) -> Option<Square> {
        self.pop_lsb()
    }
}

impl fmt::Display for Bitboard {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            for file in 0..8 {
                let sq = Square(rank * 8 + file);
                write!(f, "{} ", if self.contains(sq) { '1' } else { '.' })?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_clear_contains() {
        let mut bb = Bitboard::EMPTY;
        let e4 = Square::from_str("e4").unwrap();
        assert!(!bb.contains(e4));
        bb.set(e4);
        assert!(bb.contains(e4));
        assert_eq!(bb.count(), 1);
        bb.clear(e4);
        assert!(!bb.contains(e4));
    }

    #[test]
    fn pop_lsb_iterates() {
        let mut bb = Bitboard::EMPTY;
        bb.set(Square::from_str("a1").unwrap());
        bb.set(Square::from_str("h8").unwrap());
        let squares: Vec<_> = bb.collect();
        assert_eq!(squares.len(), 2);
        assert_eq!(squares[0].to_string(), "a1");
        assert_eq!(squares[1].to_string(), "h8");
    }

    #[test]
    fn lsb_and_pop_on_empty_board() {
        let mut bb = Bitboard::EMPTY;
        assert!(bb.lsb().is_none());
        assert!(bb.pop_lsb().is_none());
        assert!(bb.is_empty());
        assert_eq!(bb.count(), 0);
    }

    #[test]
    fn bit_operators_behave_like_sets() {
        let a1 = Square::from_str("a1").unwrap();
        let h8 = Square::from_str("h8").unwrap();
        let x = Bitboard::from_square(a1);
        let y = Bitboard::from_square(h8);
        assert_eq!((x | y).count(), 2);
        assert_eq!((x & y).count(), 0);
        assert_eq!((x ^ y).count(), 2, "XOR ikkala bitni saqlashi kerak");
        assert_eq!((x ^ x).count(), 0, "o'zi bilan XOR nol berishi kerak");
        let mut z = x;
        z |= y;
        assert_eq!(z.count(), 2);
        z &= y;
        assert_eq!(z, y, "AND-assign kesishmani qoldirishi kerak");
        z ^= y;
        assert!(z.is_empty(), "XOR-assign bitni o'chirishi kerak");
    }

    #[test]
    fn display_renders_board_from_rank8_down() {
        let mut bb = Bitboard::EMPTY;
        bb.set(Square::from_str("a1").unwrap());
        bb.set(Square::from_str("h8").unwrap());
        let text = format!("{}", bb);
        let rows: Vec<&str> = text.lines().collect();
        assert_eq!(rows.len(), 8);
        assert!(
            rows[0].trim_end().ends_with('1'),
            "h8 8-qatorda ko'rinmadi: {}",
            rows[0]
        );
        assert!(
            rows[7].starts_with('1'),
            "a1 1-qatorda ko'rinmadi: {}",
            rows[7]
        );
        assert_eq!(text.matches('1').count(), 2);
    }

    #[test]
    fn rank_bb() {
        assert_eq!(Bitboard::rank_bb(Rank(0)).count(), 8);
        let a1 = Square::from_str("a1").unwrap();
        assert!(Bitboard::rank_bb(Rank(0)).contains(a1));
    }
}
