use crate::moves::Move;
use crate::board::{Board, CastlingRights};
use crate::types::{Color, Piece, PieceType, Square};

pub type Mailbox = [Option<Piece>; 64];

pub const NUM_SQUARES: usize = 64;

pub const HISTORY_STEPS: usize = 8;
pub const SQ_FEATURES: usize = 13 + 12 * HISTORY_STEPS;

pub const GLOBAL_FEATURES: usize = 8;
pub const INPUT_SIZE: usize = NUM_SQUARES * SQ_FEATURES + GLOBAL_FEATURES;
pub const ACTION_SIZE: usize = NUM_SQUARES * 73;

const QUEEN_DIRS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const KNIGHT_DIRS: [(i32, i32); 8] = [
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
];
const UNDER_DC: [i32; 3] = [0, -1, 1];

#[inline]
fn piece_idx(pt: PieceType) -> usize {
    pt.index()
}

#[inline]
fn sq_rc(sq: Square) -> (i32, i32) {
    (sq.rank().0 as i32, sq.file().0 as i32)
}

#[inline]
fn rc_to_sq(rank: i32, file: i32) -> Option<Square> {
    if (0..8).contains(&rank) && (0..8).contains(&file) {
        Some(Square::new((rank * 8 + file) as u8))
    } else {
        None
    }
}

pub fn move_to_plane(from: Square, to: Square, promotion: Option<PieceType>) -> usize {
    let (fr, fc) = sq_rc(from);
    let (tr, tc) = sq_rc(to);
    let dr = tr - fr;
    let dc = tc - fc;
    if let Some(role) = promotion {
        if role == PieceType::Knight || role == PieceType::Bishop || role == PieceType::Rook {
            let di = UNDER_DC.iter().position(|&x| x == dc).unwrap();
            let pi = match role {
                PieceType::Knight => 0,
                PieceType::Bishop => 1,
                PieceType::Rook => 2,
                _ => unreachable!(),
            };
            return 56 + 8 + di * 3 + pi;
        }
    }
    if let Some(k) = KNIGHT_DIRS.iter().position(|&(a, b)| a == dr && b == dc) {
        return 56 + k;
    }
    let dist = dr.abs().max(dc.abs());
    let udr = (dr > 0) as i32 - (dr < 0) as i32;
    let udc = (dc > 0) as i32 - (dc < 0) as i32;
    let dir_idx = QUEEN_DIRS
        .iter()
        .position(|&(a, b)| a == udr && b == udc)
        .unwrap();
    dir_idx * 7 + (dist as usize - 1)
}

pub fn plane_to_move(from: Square, plane: usize) -> Option<(Square, Option<PieceType>, bool)> {
    let (fr, fc) = sq_rc(from);
    if plane < 56 {
        let dir_idx = plane / 7;
        let dist = (plane % 7 + 1) as i32;
        let (dr, dc) = QUEEN_DIRS[dir_idx];
        Some((rc_to_sq(fr + dr * dist, fc + dc * dist)?, None, true))
    } else if plane < 64 {
        let (dr, dc) = KNIGHT_DIRS[plane - 56];
        Some((rc_to_sq(fr + dr, fc + dc)?, None, false))
    } else {
        let idx = plane - 64;
        let di = idx / 3;
        let pi = idx % 3;
        let dc = UNDER_DC[di];
        let role = match pi {
            0 => PieceType::Knight,
            1 => PieceType::Bishop,
            2 => PieceType::Rook,
            _ => unreachable!(),
        };
        Some((rc_to_sq(fr + 1, fc + dc)?, Some(role), false))
    }
}

pub fn move_to_action(mv: &Move, flip: bool) -> usize {
    let (mut from, mut to) = (mv.from, mv.to);
    let promo = mv.promotion();
    if flip {
        from = from.flip_vertical();
        to = to.flip_vertical();
    }
    let plane = move_to_plane(from, to, promo);
    from.index() * 73 + plane
}

impl Board {
    pub fn legal_actions(&self) -> Vec<u32> {
        let flip = self.turn == Color::Black;
        self.legal_moves()
            .iter()
            .map(|mv| move_to_action(mv, flip) as u32)
            .collect()
    }

    pub fn action_to_move(&self, action: u32) -> Option<Move> {
        let from_idx = (action / 73) as u8;
        let plane = (action % 73) as usize;
        let from = Square::new(from_idx);
        let flip = self.turn == Color::Black;
        let (to_canon, under_promo, queenmaybe) = plane_to_move(from, plane)?;
        let real_from = if flip { from.flip_vertical() } else { from };
        let real_to = if flip {
            to_canon.flip_vertical()
        } else {
            to_canon
        };
        let mut promotion = under_promo;
        if queenmaybe {
            if let Some(p) = self.piece_at(real_from) {
                let tr = real_to.rank().0;
                if p.piece_type == PieceType::Pawn && (tr == 0 || tr == 7) {
                    promotion = Some(PieceType::Queen);
                }
            }
        }
        self.legal_moves()
            .into_iter()
            .find(|&mv| mv.from == real_from && mv.to == real_to && mv.promotion() == promotion)
    }

    #[cfg(test)]
    pub fn encode(&self) -> Vec<f32> {
        self.encode_full_boards(&[], false, false)
    }

    pub fn encode_full_boards(&self, history: &[Board], rep2: bool, rep3: bool) -> Vec<f32> {
        let mut feat = vec![0.0f32; INPUT_SIZE];
        self.encode_into(history.iter().map(|b| &b.mailbox), rep2, rep3, &mut feat);
        feat
    }

    pub fn encode_into<'a>(
        &self,
        history: impl Iterator<Item = &'a Mailbox>,
        rep2: bool,
        rep3: bool,
        feat: &mut [f32],
    ) {
        let (me, opp) = (self.turn, self.turn.opposite());
        let flip = if me == Color::Black { 56 } else { 0 };
        let mut put = |mailbox: &Mailbox, offset: usize| {
            for (sq, piece) in mailbox.iter().enumerate() {
                if let Some(p) = piece {
                    let side = if p.color == me { 0 } else { 6 };
                    feat[(sq ^ flip) * SQ_FEATURES + offset + side + piece_idx(p.piece_type)] = 1.0;
                }
            }
        };
        put(&self.mailbox, 0);
        for (h, mailbox) in history.enumerate().take(HISTORY_STEPS) {
            put(mailbox, 13 + h * 12);
        }
        if let Some(ep) = self.ep_square {
            feat[(ep.index() ^ flip) * SQ_FEATURES + 12] = 1.0;
        }
        let bit = |b: bool| if b { 1.0 } else { 0.0 };
        let go = NUM_SQUARES * SQ_FEATURES;
        feat[go] = bit(self.castling.has(CastlingRights::king_side(me)));
        feat[go + 1] = bit(self.castling.has(CastlingRights::queen_side(me)));
        feat[go + 2] = bit(self.castling.has(CastlingRights::king_side(opp)));
        feat[go + 3] = bit(self.castling.has(CastlingRights::queen_side(opp)));
        feat[go + 4] = (self.halfmove_clock.min(100) as f32) / 100.0;
        feat[go + 5] = bit(rep2);
        feat[go + 6] = bit(rep3);
        feat[go + 7] = bit(self.in_check());
    }
}

pub fn action_squares() -> Vec<Option<(u8, u8, u8)>> {
    (0..ACTION_SIZE)
        .map(|a| {
            let from = Square::new((a / 73) as u8);
            let (to, promo, _) = plane_to_move(from, a % 73)?;
            let under = match promo {
                None => 0,
                Some(_) if to.rank().0 != 7 => return None,
                Some(p) => p.index() as u8,
            };
            Some((from.0, to.0, under))
        })
        .collect()
}

pub fn mirror_actions() -> &'static [u16] {
    static TABLE: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..ACTION_SIZE)
            .map(|a| {
                let from = Square::new((a / 73) as u8);
                match plane_to_move(from, a % 73) {
                    Some((to, promo, _)) => {
                        let (f, t) = (Square::new(from.0 ^ 7), Square::new(to.0 ^ 7));
                        (f.index() * 73 + move_to_plane(f, t, promo)) as u16
                    }
                    None => a as u16,
                }
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(INPUT_SIZE, 6984);
        assert_eq!(ACTION_SIZE, 4672);
        assert_eq!(SQ_FEATURES, 109);
        assert_eq!(GLOBAL_FEATURES, 8);
    }

    #[test]
    fn startpos_encode() {
        let b = Board::startpos();
        let x = b.encode();
        assert_eq!(x.len(), INPUT_SIZE);
        let mut piece_sum = 0.0f32;
        for sq in 0..64 {
            let base = sq * SQ_FEATURES;
            for i in 0..12 {
                piece_sum += x[base + i];
            }
        }
        assert_eq!(piece_sum, 32.0);
        let go = NUM_SQUARES * SQ_FEATURES;
        assert_eq!(x[go] + x[go + 1] + x[go + 2] + x[go + 3], 4.0);
        assert_eq!(x[go + 7], 0.0);
    }

    #[test]
    fn startpos_20_actions() {
        let b = Board::startpos();
        let acts = b.legal_actions();
        assert_eq!(acts.len(), 20);
        for a in &acts {
            assert!(*a < ACTION_SIZE as u32);
        }
    }

    #[test]
    fn action_roundtrip_startpos() {
        let b = Board::startpos();
        let flip = b.turn == Color::Black;
        for mv in b.legal_moves() {
            let a = move_to_action(&mv, flip);
            let mv2 = b.action_to_move(a as u32).expect("action_to_move None");
            assert_eq!(mv2, mv, "round-trip xato: {}", mv.to_uci());
        }
    }

    #[test]
    fn action_roundtrip_fuzz() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/P7/8/8/8/8/8/k6K w - - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            let flip = b.turn == Color::Black;
            for mv in b.legal_moves() {
                let a = move_to_action(&mv, flip);
                assert!(a < ACTION_SIZE);
                let mv2 = b
                    .action_to_move(a as u32)
                    .unwrap_or_else(|| panic!("None: {} @ {}", mv.to_uci(), fen));
                assert_eq!(mv2, mv, "xato: {} @ {}", mv.to_uci(), fen);
            }
        }
    }

    #[test]
    fn action_squares_match_legal_moves() {
        let table = action_squares();
        assert_eq!(table.len(), ACTION_SIZE);
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "1r2k3/P7/8/8/8/8/2p4p/1N2K1R1 b - - 0 1",
            "1r2k3/P7/8/8/8/8/2p4p/1N2K1R1 w - - 0 1",
        ] {
            let b = Board::from_fen(fen).unwrap();
            let flip = b.turn == Color::Black;
            let sq = |s: Square| if flip { s.0 ^ 56 } else { s.0 };
            for mv in b.legal_moves() {
                let under = match mv.promotion() {
                    Some(PieceType::Knight) => 1,
                    Some(PieceType::Bishop) => 2,
                    Some(PieceType::Rook) => 3,
                    _ => 0,
                };
                let got = table[move_to_action(&mv, flip)];
                assert_eq!(
                    got,
                    Some((sq(mv.from), sq(mv.to), under)),
                    "{}",
                    mv.to_uci()
                );
            }
        }
    }

    #[test]
    fn canonical_symmetry() {
        let bw =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let bb =
            Board::from_fen("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1").unwrap();
        assert_eq!(bw.encode(), bb.encode(), "kanonik simmetriya buzildi");
    }
}
