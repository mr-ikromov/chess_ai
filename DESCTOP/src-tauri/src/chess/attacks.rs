use std::sync::OnceLock;
use crate::chess::bitboard::Bitboard;
use crate::chess::types::{Color, Square};

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

fn sliding_attack(sq: Square, dirs: &[(i8, i8); 4], occ: Bitboard) -> Bitboard {
    let mut bb = Bitboard::EMPTY;
    for &(df, dr) in dirs {
        let mut cur = sq;
        while let Some(next) = cur.offset(df, dr) {
            bb.set(next);
            if occ.contains(next) {
                break;
            }
            cur = next;
        }
    }
    bb
}

fn relevant_mask(sq: Square, dirs: &[(i8, i8); 4]) -> u64 {
    let mut bb = 0u64;
    for &(df, dr) in dirs {
        let mut cur = sq;
        while let Some(next) = cur.offset(df, dr) {
            if next.offset(df, dr).is_some() {
                bb |= 1u64 << next.0;
            }
            cur = next;
        }
    }
    bb
}

struct MagicRng(u64);

impl MagicRng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    table: Vec<Bitboard>,
}

impl Magic {
    #[inline(always)]
    fn attacks(&self, occ: u64) -> Bitboard {
        let idx = (((occ & self.mask).wrapping_mul(self.magic)) >> self.shift) as usize;
        debug_assert!(idx < self.table.len(), "magic indeksi chegaradan chiqdi");
        unsafe { *self.table.get_unchecked(idx) }
    }
}

fn build_magic(sq: Square, dirs: &[(i8, i8); 4], rng: &mut MagicRng) -> Magic {
    let mask = relevant_mask(sq, dirs);
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let n = 1usize << bits;
    let mut occs = vec![0u64; n];
    let mut refs = vec![Bitboard::EMPTY; n];
    let mut sub = 0u64;
    for i in 0..n {
        occs[i] = sub;
        refs[i] = sliding_attack(sq, dirs, Bitboard(sub));
        sub = sub.wrapping_sub(mask) & mask;
    }
    const UNUSED: u64 = u64::MAX;
    loop {
        let magic = rng.sparse();
        if (mask.wrapping_mul(magic) & 0xFF00_0000_0000_0000).count_ones() < 6 {
            continue;
        }
        let mut table = vec![Bitboard(UNUSED); n];
        let mut ok = true;
        for i in 0..n {
            let idx = ((occs[i].wrapping_mul(magic)) >> shift) as usize;
            if table[idx].0 == UNUSED {
                table[idx] = refs[i];
            } else if table[idx] != refs[i] {
                ok = false;
                break;
            }
        }
        if ok {
            return Magic {
                mask,
                magic,
                shift,
                table,
            };
        }
    }
}

const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

const KING_DELTAS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

struct Tables {
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    pawn: [[Bitboard; 64]; 2],
    rook_magics: Vec<Magic>,
    bishop_magics: Vec<Magic>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let mut knight = [Bitboard::EMPTY; 64];
        let mut king = [Bitboard::EMPTY; 64];
        let mut pawn = [[Bitboard::EMPTY; 64]; 2];
        for i in 0..64u8 {
            let sq = Square(i);
            let mut kb = Bitboard::EMPTY;
            for (df, dr) in KNIGHT_DELTAS {
                if let Some(t) = sq.offset(df, dr) {
                    kb.set(t);
                }
            }
            knight[i as usize] = kb;
            let mut gb = Bitboard::EMPTY;
            for (df, dr) in KING_DELTAS {
                if let Some(t) = sq.offset(df, dr) {
                    gb.set(t);
                }
            }
            king[i as usize] = gb;
            let mut wp = Bitboard::EMPTY;
            if let Some(t) = sq.offset(-1, 1) {
                wp.set(t);
            }
            if let Some(t) = sq.offset(1, 1) {
                wp.set(t);
            }
            pawn[Color::White.index()][i as usize] = wp;
            let mut bp = Bitboard::EMPTY;
            if let Some(t) = sq.offset(-1, -1) {
                bp.set(t);
            }
            if let Some(t) = sq.offset(1, -1) {
                bp.set(t);
            }
            pawn[Color::Black.index()][i as usize] = bp;
        }
        let mut rng = MagicRng(0x00d3_adbe_efca_fe11);
        let mut rook_magics = Vec::with_capacity(64);
        let mut bishop_magics = Vec::with_capacity(64);
        for i in 0..64u8 {
            let sq = Square(i);
            rook_magics.push(build_magic(sq, &ROOK_DIRS, &mut rng));
            bishop_magics.push(build_magic(sq, &BISHOP_DIRS, &mut rng));
        }
        Tables {
            knight,
            king,
            pawn,
            rook_magics,
            bishop_magics,
        }
    })
}

#[inline]
pub fn knight_attacks(sq: Square) -> Bitboard {
    tables().knight[sq.index()]
}

#[inline]
pub fn king_attacks(sq: Square) -> Bitboard {
    tables().king[sq.index()]
}

#[inline]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    tables().pawn[color.index()][sq.index()]
}

#[inline]
pub fn bishop_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    tables().bishop_magics[sq.index()].attacks(occupied.0)
}

#[inline]
pub fn rook_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    tables().rook_magics[sq.index()].attacks(occupied.0)
}

#[inline]
pub fn queen_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    bishop_attacks(sq, occupied) | rook_attacks(sq, occupied)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knight_center_and_corner() {
        let d4 = Square::from_str("d4").unwrap();
        assert_eq!(knight_attacks(d4).count(), 8);
        let a1 = Square::from_str("a1").unwrap();
        assert_eq!(knight_attacks(a1).count(), 2);
        assert!(knight_attacks(a1).contains(Square::from_str("b3").unwrap()));
        assert!(knight_attacks(a1).contains(Square::from_str("c2").unwrap()));
    }

    #[test]
    fn king_center_and_corner() {
        let e4 = Square::from_str("e4").unwrap();
        assert_eq!(king_attacks(e4).count(), 8);
        let a1 = Square::from_str("a1").unwrap();
        assert_eq!(king_attacks(a1).count(), 3);
    }

    #[test]
    fn pawn_attacks_directions() {
        let e4 = Square::from_str("e4").unwrap();
        let wa = pawn_attacks(Color::White, e4);
        assert_eq!(wa.count(), 2);
        assert!(wa.contains(Square::from_str("d5").unwrap()));
        assert!(wa.contains(Square::from_str("f5").unwrap()));
        let ba = pawn_attacks(Color::Black, e4);
        assert!(ba.contains(Square::from_str("d3").unwrap()));
        assert!(ba.contains(Square::from_str("f3").unwrap()));
        let a4 = Square::from_str("a4").unwrap();
        assert_eq!(pawn_attacks(Color::White, a4).count(), 1);
    }

    #[test]
    fn rook_empty_board() {
        let a1 = Square::from_str("a1").unwrap();
        assert_eq!(rook_attacks(a1, Bitboard::EMPTY).count(), 14);
    }

    #[test]
    fn rook_blocked() {
        let a1 = Square::from_str("a1").unwrap();
        let mut occ = Bitboard::EMPTY;
        occ.set(Square::from_str("a4").unwrap());
        let att = rook_attacks(a1, occ);
        assert!(att.contains(Square::from_str("a2").unwrap()));
        assert!(att.contains(Square::from_str("a4").unwrap()));
        assert!(!att.contains(Square::from_str("a5").unwrap()));
    }

    #[test]
    fn bishop_empty_board() {
        let c1 = Square::from_str("c1").unwrap();
        assert_eq!(bishop_attacks(c1, Bitboard::EMPTY).count(), 7);
        let d4 = Square::from_str("d4").unwrap();
        assert_eq!(bishop_attacks(d4, Bitboard::EMPTY).count(), 13);
    }

    #[test]
    fn queen_combines() {
        let d4 = Square::from_str("d4").unwrap();
        let q = queen_attacks(d4, Bitboard::EMPTY);
        let expected =
            rook_attacks(d4, Bitboard::EMPTY).count() + bishop_attacks(d4, Bitboard::EMPTY).count();
        assert_eq!(q.count(), expected);
    }
}
