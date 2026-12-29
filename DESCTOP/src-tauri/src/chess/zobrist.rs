use std::sync::OnceLock;
use crate::chess::board::Board;
use crate::chess::types::{Color, File, PieceType, Square};

struct Zobrist {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    ep_file: [u64; 8],
    side: u64,
}

static ZOBRIST: OnceLock<Zobrist> = OnceLock::new();

fn zobrist() -> &'static Zobrist {
    ZOBRIST.get_or_init(|| {
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            state = state.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        let mut pieces = [[[0u64; 64]; 6]; 2];
        #[allow(clippy::needless_range_loop)]
        for c in 0..2 {
            #[allow(clippy::needless_range_loop)]
            for p in 0..6 {
                #[allow(clippy::needless_range_loop)]
                for s in 0..64 {
                    pieces[c][p][s] = next();
                }
            }
        }
        let mut castling = [0u64; 16];
        for x in castling.iter_mut() {
            *x = next();
        }
        let mut ep_file = [0u64; 8];
        for x in ep_file.iter_mut() {
            *x = next();
        }
        let side = next();
        Zobrist {
            pieces,
            castling,
            ep_file,
            side,
        }
    })
}

#[inline]
pub fn piece_key(color: Color, pt: PieceType, sq: Square) -> u64 {
    zobrist().pieces[color.index()][pt.index()][sq.index()]
}

#[inline]
pub fn castling_key(mask: u8) -> u64 {
    zobrist().castling[(mask & 0b1111) as usize]
}

#[inline]
pub fn ep_file_key(file: File) -> u64 {
    zobrist().ep_file[file.0 as usize]
}

#[inline]
pub fn side_key() -> u64 {
    zobrist().side
}

impl Board {
    #[inline]
    pub fn zobrist_hash(&self) -> u64 {
        self.zobrist
    }

    pub fn recompute_zobrist(&mut self) {
        let z = zobrist();
        let mut h = 0u64;
        for color in [Color::White, Color::Black] {
            for pt in PieceType::ALL {
                let mut bb = self.piece_bb(color, pt);
                while let Some(sq) = bb.pop_lsb() {
                    h ^= z.pieces[color.index()][pt.index()][sq.index()];
                }
            }
        }
        h ^= z.castling[(self.castling.0 & 0b1111) as usize];
        if let Some(ep) = self.ep_square {
            h ^= z.ep_file[ep.file().0 as usize];
        }
        if self.turn == Color::Black {
            h ^= z.side;
        }
        self.zobrist = h;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_position_same_hash() {
        let a = Board::startpos();
        let b = Board::startpos();
        assert_eq!(a.zobrist_hash(), b.zobrist_hash());
    }

    #[test]
    fn different_position_different_hash() {
        let a = Board::startpos();
        let b =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        assert_ne!(a.zobrist_hash(), b.zobrist_hash());
    }

    #[test]
    fn halfmove_irrelevant_to_hash() {
        let a = Board::from_fen("8/8/8/4k3/8/4K3/8/4R3 w - - 0 1").unwrap();
        let b = Board::from_fen("8/8/8/4k3/8/4K3/8/4R3 w - - 50 30").unwrap();
        assert_eq!(a.zobrist_hash(), b.zobrist_hash());
    }

    #[test]
    fn incremental_matches_recompute() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ];
        for fen in &fens {
            let mut b = Board::from_fen(fen).unwrap();
            for mv in b.legal_moves() {
                let undo = b.make_move(mv);
                let h_incremental = b.zobrist_hash();
                let mut b2 = b.clone();
                b2.recompute_zobrist();
                let h_recompute = b2.zobrist_hash();
                assert_eq!(
                    h_incremental,
                    h_recompute,
                    "inkremental != recompute: {} after {}",
                    mv.to_uci(),
                    fen
                );
                b.unmake_move(mv, undo);
            }
        }
    }
}

#[cfg(test)]
mod deep_audit {
    use std::collections::HashMap;
    use crate::chess::board::Board;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn incremental_hash_never_drifts_and_collisions_are_absent() {
        let mut rng = Rng(0x2026_1119);
        let mut seen: HashMap<u64, String> = HashMap::new();
        let mut collisions = 0u32;
        let mut drifts = 0u32;
        let mut positions = 0u64;
        for _ in 0..600 {
            let mut b = Board::startpos();
            for _ in 0..180 {
                let moves = b.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let mv = moves[(rng.next() as usize) % moves.len()];
                b.make_move(mv);
                positions += 1;
                let mut fresh = b.clone();
                fresh.recompute_zobrist();
                if fresh.zobrist != b.zobrist {
                    drifts += 1;
                }
                let key = format!(
                    "{} {} {} {}",
                    b.to_fen().split_whitespace().next().unwrap(),
                    if b.turn == crate::chess::types::Color::White {
                        "w"
                    } else {
                        "b"
                    },
                    b.castling.0,
                    b.ep_square.map(|s| s.0 as i32).unwrap_or(-1)
                );
                match seen.get(&b.zobrist) {
                    Some(prev) if *prev != key => collisions += 1,
                    Some(_) => {}
                    None => {
                        seen.insert(b.zobrist, key);
                    }
                }
            }
        }
        println!(
            "pozitsiya={} unikal_hash={} drift={} toqnashuv={}",
            positions,
            seen.len(),
            drifts,
            collisions
        );
        assert_eq!(drifts, 0, "inkremental zobrist recompute bilan mos emas");
        assert_eq!(collisions, 0, "zobrist to'qnashuvi");
    }
}
