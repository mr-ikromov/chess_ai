use std::sync::OnceLock;
use crate::chess::bitboard::Bitboard;
use crate::chess::moves::{Move, MoveFlag};
use crate::chess::board::{Board, CastlingRights};
use crate::chess::types::{Color, File, PieceType, Rank, Square};
use crate::chess::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};

struct LineTables {
    between: Vec<u64>,
    line: Vec<u64>,
}

static LINES: OnceLock<LineTables> = OnceLock::new();

const ALL_DIRS: [(i8, i8); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

fn line_tables() -> &'static LineTables {
    LINES.get_or_init(|| {
        let mut between = vec![0u64; 64 * 64];
        let mut line = vec![0u64; 64 * 64];
        for a in 0..64u8 {
            let sa = Square(a);
            for &(df, dr) in ALL_DIRS.iter() {
                let mut ray = 0u64;
                let mut full_dir = 0u64;
                let mut cur = sa;
                while let Some(next) = cur.offset(df, dr) {
                    full_dir |= 1u64 << next.0;
                    cur = next;
                }
                let (rdf, rdr) = (-df, -dr);
                let mut back_dir = 0u64;
                let mut cur = sa;
                while let Some(next) = cur.offset(rdf, rdr) {
                    back_dir |= 1u64 << next.0;
                    cur = next;
                }
                let full_line = full_dir | back_dir | (1u64 << a);
                let mut cur = sa;
                while let Some(b) = cur.offset(df, dr) {
                    let idx = a as usize * 64 + b.0 as usize;
                    between[idx] = ray;
                    line[idx] = full_line;
                    ray |= 1u64 << b.0;
                    cur = b;
                }
            }
        }
        LineTables { between, line }
    })
}

#[inline]
fn between_bb(a: Square, b: Square) -> u64 {
    line_tables().between[a.0 as usize * 64 + b.0 as usize]
}

#[inline]
fn line_bb(a: Square, b: Square) -> u64 {
    line_tables().line[a.0 as usize * 64 + b.0 as usize]
}

impl Board {
    pub fn is_attacked_by(&self, sq: Square, by: Color) -> bool {
        let pawns = self.piece_bb(by, PieceType::Pawn);
        if !(pawn_attacks(by.opposite(), sq) & pawns).is_empty() {
            return true;
        }
        let knights = self.piece_bb(by, PieceType::Knight);
        if !(knight_attacks(sq) & knights).is_empty() {
            return true;
        }
        let kings = self.piece_bb(by, PieceType::King);
        if !(king_attacks(sq) & kings).is_empty() {
            return true;
        }
        let bishops_queens =
            self.piece_bb(by, PieceType::Bishop) | self.piece_bb(by, PieceType::Queen);
        if !(bishop_attacks(sq, self.all) & bishops_queens).is_empty() {
            return true;
        }
        let rooks_queens = self.piece_bb(by, PieceType::Rook) | self.piece_bb(by, PieceType::Queen);
        !(rook_attacks(sq, self.all) & rooks_queens).is_empty()
    }

    fn attackers_to_sq(&self, sq: Square, by: Color, occ: Bitboard) -> Bitboard {
        let pawns = self.piece_bb(by, PieceType::Pawn);
        let knights = self.piece_bb(by, PieceType::Knight);
        let kings = self.piece_bb(by, PieceType::King);
        let bq = self.piece_bb(by, PieceType::Bishop) | self.piece_bb(by, PieceType::Queen);
        let rq = self.piece_bb(by, PieceType::Rook) | self.piece_bb(by, PieceType::Queen);
        let mut res = Bitboard::EMPTY;
        res |= pawn_attacks(by.opposite(), sq) & pawns;
        res |= knight_attacks(sq) & knights;
        res |= king_attacks(sq) & kings;
        res |= bishop_attacks(sq, occ) & bq;
        res |= rook_attacks(sq, occ) & rq;
        res
    }

    fn enemy_attack_map(&self, by: Color, occ: Bitboard) -> Bitboard {
        let mut att = Bitboard::EMPTY;
        let mut p = self.piece_bb(by, PieceType::Pawn);
        while let Some(s) = p.pop_lsb() {
            att |= pawn_attacks(by, s);
        }
        let mut n = self.piece_bb(by, PieceType::Knight);
        while let Some(s) = n.pop_lsb() {
            att |= knight_attacks(s);
        }
        let mut k = self.piece_bb(by, PieceType::King);
        while let Some(s) = k.pop_lsb() {
            att |= king_attacks(s);
        }
        let mut bq = self.piece_bb(by, PieceType::Bishop) | self.piece_bb(by, PieceType::Queen);
        while let Some(s) = bq.pop_lsb() {
            att |= bishop_attacks(s, occ);
        }
        let mut rq = self.piece_bb(by, PieceType::Rook) | self.piece_bb(by, PieceType::Queen);
        while let Some(s) = rq.pop_lsb() {
            att |= rook_attacks(s, occ);
        }
        att
    }

    fn compute_pins(&self, us: Color, ksq: Square, them: Color, all: Bitboard) -> Bitboard {
        let own = self.occupied[us.index()];
        let diag = self.piece_bb(them, PieceType::Bishop) | self.piece_bb(them, PieceType::Queen);
        let orth = self.piece_bb(them, PieceType::Rook) | self.piece_bb(them, PieceType::Queen);
        let snipers = (bishop_attacks(ksq, Bitboard::EMPTY) & diag)
            | (rook_attacks(ksq, Bitboard::EMPTY) & orth);
        let mut pinned = Bitboard::EMPTY;
        let mut sn = snipers;
        while let Some(sniper) = sn.pop_lsb() {
            let btw = Bitboard(between_bb(ksq, sniper) & all.0);
            if btw.count() == 1 && !(btw & own).is_empty() {
                pinned |= btw;
            }
        }
        pinned
    }

    pub fn in_check(&self) -> bool {
        let ksq = self.king_square(self.turn);
        self.is_attacked_by(ksq, self.turn.opposite())
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let us = self.turn;
        let them = us.opposite();
        let ksq = self.king_square(us);
        let own = self.occupied[us.index()];
        let all = self.all;
        let mut out = Vec::with_capacity(48);
        let occ_no_king = Bitboard(all.0 & !(1u64 << ksq.0));
        let danger = self.enemy_attack_map(them, occ_no_king);
        let checkers = self.attackers_to_sq(ksq, them, all);
        let num_checkers = checkers.count();
        let mut kt = king_attacks(ksq) & !own & !danger;
        while let Some(to) = kt.pop_lsb() {
            out.push(Move::normal(ksq, to));
        }
        if num_checkers >= 2 {
            return out;
        }
        let check_mask: u64 = if num_checkers == 1 {
            let checker = checkers.lsb().unwrap();
            between_bb(ksq, checker) | (1u64 << checker.0)
        } else {
            !0u64
        };
        let pinned = self.compute_pins(us, ksq, them, all);
        let target_mask = |from: Square| -> u64 {
            let mut m = check_mask & !own.0;
            if !(pinned & Bitboard::from_square(from)).is_empty() {
                m &= line_bb(ksq, from);
            }
            m
        };
        let mut kn = self.piece_bb(us, PieceType::Knight);
        while let Some(from) = kn.pop_lsb() {
            if !(pinned & Bitboard::from_square(from)).is_empty() {
                continue;
            }
            let mut t = Bitboard(knight_attacks(from).0 & target_mask(from));
            while let Some(to) = t.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
        let mut bi = self.piece_bb(us, PieceType::Bishop);
        while let Some(from) = bi.pop_lsb() {
            let mut t = Bitboard(bishop_attacks(from, all).0 & target_mask(from));
            while let Some(to) = t.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
        let mut ro = self.piece_bb(us, PieceType::Rook);
        while let Some(from) = ro.pop_lsb() {
            let mut t = Bitboard(rook_attacks(from, all).0 & target_mask(from));
            while let Some(to) = t.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
        let mut qu = self.piece_bb(us, PieceType::Queen);
        while let Some(from) = qu.pop_lsb() {
            let mut t = Bitboard(queen_attacks(from, all).0 & target_mask(from));
            while let Some(to) = t.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
        self.gen_pawn_moves_legal(&mut out, us, them, ksq, pinned, check_mask, all);
        if num_checkers == 0 {
            self.gen_castling_legal(&mut out, us, them, danger);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_pawn_moves_legal(
        &self,
        out: &mut Vec<Move>,
        us: Color,
        them: Color,
        ksq: Square,
        pinned: Bitboard,
        check_mask: u64,
        all: Bitboard,
    ) {
        let enemy = self.occupied[them.index()];
        let fwd = us.forward();
        let start_rank = if us == Color::White { 1 } else { 6 };
        let promo_rank = if us == Color::White { 7 } else { 0 };
        let mut bb = self.piece_bb(us, PieceType::Pawn);
        while let Some(from) = bb.pop_lsb() {
            let is_pinned = !(pinned & Bitboard::from_square(from)).is_empty();
            let pin_line = if is_pinned { line_bb(ksq, from) } else { !0u64 };
            if let Some(to) = from.offset(0, fwd) {
                if !all.contains(to) {
                    let to_bit = 1u64 << to.0;
                    if (to_bit & pin_line) != 0 && (to_bit & check_mask) != 0 {
                        if to.rank().0 == promo_rank {
                            push_promotions(out, from, to);
                        } else {
                            out.push(Move::normal(from, to));
                        }
                    }
                    if from.rank().0 == start_rank {
                        if let Some(to2) = from.offset(0, 2 * fwd) {
                            if !all.contains(to2) {
                                let b2 = 1u64 << to2.0;
                                if (b2 & pin_line) != 0 && (b2 & check_mask) != 0 {
                                    out.push(Move::new(from, to2, MoveFlag::DoublePush));
                                }
                            }
                        }
                    }
                }
            }
            let mut cap = pawn_attacks(us, from) & enemy;
            while let Some(to) = cap.pop_lsb() {
                let to_bit = 1u64 << to.0;
                if (to_bit & pin_line) != 0 && (to_bit & check_mask) != 0 {
                    if to.rank().0 == promo_rank {
                        push_promotions(out, from, to);
                    } else {
                        out.push(Move::normal(from, to));
                    }
                }
            }
            if let Some(ep) = self.ep_square {
                if pawn_attacks(us, from).contains(ep) {
                    let mv = Move::new(from, ep, MoveFlag::EnPassant);
                    let mut b = self.clone();
                    let undo = b.make_move(mv);
                    let ok = !b.is_attacked_by(b.king_square(us), us.opposite());
                    b.unmake_move(mv, undo);
                    if ok {
                        out.push(mv);
                    }
                }
            }
        }
    }

    fn gen_castling_legal(&self, out: &mut Vec<Move>, us: Color, _them: Color, danger: Bitboard) {
        let ksq = self.king_square(us);
        let rank = if us == Color::White { 0 } else { 7 };
        let king_flag = CastlingRights::king_side(us);
        let queen_flag = CastlingRights::queen_side(us);
        if self.castling.has(king_flag) {
            let f = Square::from_coords(File(5), Rank(rank));
            let g = Square::from_coords(File(6), Rank(rank));
            if !self.all.contains(f)
                && !self.all.contains(g)
                && !danger.contains(f)
                && !danger.contains(g)
            {
                out.push(Move::new(ksq, g, MoveFlag::Castle));
            }
        }
        if self.castling.has(queen_flag) {
            let b = Square::from_coords(File(1), Rank(rank));
            let c = Square::from_coords(File(2), Rank(rank));
            let d = Square::from_coords(File(3), Rank(rank));
            if !self.all.contains(b)
                && !self.all.contains(c)
                && !self.all.contains(d)
                && !danger.contains(c)
                && !danger.contains(d)
            {
                out.push(Move::new(ksq, c, MoveFlag::Castle));
            }
        }
    }
}

#[cfg(test)]
impl Board {
    pub fn legal_moves_reference(&self) -> Vec<Move> {
        let mut pseudo = Vec::with_capacity(48);
        self.gen_pseudo_legal(&mut pseudo);
        let us = self.turn;
        let mut legal = Vec::with_capacity(pseudo.len());
        let mut b = self.clone();
        for mv in pseudo {
            let undo = b.make_move(mv);
            let ksq = b.king_square(us);
            if !b.is_attacked_by(ksq, us.opposite()) {
                legal.push(mv);
            }
            b.unmake_move(mv, undo);
        }
        legal
    }

    pub fn gen_pseudo_legal(&self, out: &mut Vec<Move>) {
        let us = self.turn;
        let them = us.opposite();
        let own = self.occupied[us.index()];
        let enemy = self.occupied[them.index()];
        self.gen_pawn_moves(out, us, enemy);
        self.gen_knight_moves(out, us, own);
        self.gen_bishop_moves(out, us, own);
        self.gen_rook_moves(out, us, own);
        self.gen_queen_moves(out, us, own);
        self.gen_king_moves(out, us, own);
        self.gen_castling(out, us);
    }

    fn gen_pawn_moves(&self, out: &mut Vec<Move>, us: Color, enemy: Bitboard) {
        let pawns = self.piece_bb(us, PieceType::Pawn);
        let fwd = us.forward();
        let start_rank = if us == Color::White { 1 } else { 6 };
        let promo_rank = if us == Color::White { 7 } else { 0 };
        let mut bb = pawns;
        while let Some(from) = bb.pop_lsb() {
            if let Some(to) = from.offset(0, fwd) {
                if !self.all.contains(to) {
                    if to.rank().0 == promo_rank {
                        push_promotions(out, from, to);
                    } else {
                        out.push(Move::normal(from, to));
                        if from.rank().0 == start_rank {
                            if let Some(to2) = from.offset(0, 2 * fwd) {
                                if !self.all.contains(to2) {
                                    out.push(Move::new(from, to2, MoveFlag::DoublePush));
                                }
                            }
                        }
                    }
                }
            }
            let atts = pawn_attacks(us, from);
            let mut cap = atts & enemy;
            while let Some(to) = cap.pop_lsb() {
                if to.rank().0 == promo_rank {
                    push_promotions(out, from, to);
                } else {
                    out.push(Move::normal(from, to));
                }
            }
            if let Some(ep) = self.ep_square {
                if atts.contains(ep) {
                    out.push(Move::new(from, ep, MoveFlag::EnPassant));
                }
            }
        }
    }

    fn gen_knight_moves(&self, out: &mut Vec<Move>, us: Color, own: Bitboard) {
        let mut bb = self.piece_bb(us, PieceType::Knight);
        while let Some(from) = bb.pop_lsb() {
            let mut targets = knight_attacks(from) & !own;
            while let Some(to) = targets.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
    }

    fn gen_bishop_moves(&self, out: &mut Vec<Move>, us: Color, own: Bitboard) {
        let mut bb = self.piece_bb(us, PieceType::Bishop);
        while let Some(from) = bb.pop_lsb() {
            let mut targets = bishop_attacks(from, self.all) & !own;
            while let Some(to) = targets.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
    }

    fn gen_rook_moves(&self, out: &mut Vec<Move>, us: Color, own: Bitboard) {
        let mut bb = self.piece_bb(us, PieceType::Rook);
        while let Some(from) = bb.pop_lsb() {
            let mut targets = rook_attacks(from, self.all) & !own;
            while let Some(to) = targets.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
    }

    fn gen_queen_moves(&self, out: &mut Vec<Move>, us: Color, own: Bitboard) {
        let mut bb = self.piece_bb(us, PieceType::Queen);
        while let Some(from) = bb.pop_lsb() {
            let mut targets = queen_attacks(from, self.all) & !own;
            while let Some(to) = targets.pop_lsb() {
                out.push(Move::normal(from, to));
            }
        }
    }

    fn gen_king_moves(&self, out: &mut Vec<Move>, us: Color, own: Bitboard) {
        let from = self.king_square(us);
        let mut targets = king_attacks(from) & !own;
        while let Some(to) = targets.pop_lsb() {
            out.push(Move::normal(from, to));
        }
    }

    fn gen_castling(&self, out: &mut Vec<Move>, us: Color) {
        let ksq = self.king_square(us);
        let them = us.opposite();
        if self.is_attacked_by(ksq, them) {
            return;
        }
        let rank = if us == Color::White { 0 } else { 7 };
        let king_flag = CastlingRights::king_side(us);
        let queen_flag = CastlingRights::queen_side(us);
        if self.castling.has(king_flag) {
            let f = Square::from_coords(File(5), Rank(rank));
            let g = Square::from_coords(File(6), Rank(rank));
            if !self.all.contains(f)
                && !self.all.contains(g)
                && !self.is_attacked_by(f, them)
                && !self.is_attacked_by(g, them)
            {
                out.push(Move::new(ksq, g, MoveFlag::Castle));
            }
        }
        if self.castling.has(queen_flag) {
            let b = Square::from_coords(File(1), Rank(rank));
            let c = Square::from_coords(File(2), Rank(rank));
            let d = Square::from_coords(File(3), Rank(rank));
            if !self.all.contains(b)
                && !self.all.contains(c)
                && !self.all.contains(d)
                && !self.is_attacked_by(c, them)
                && !self.is_attacked_by(d, them)
            {
                out.push(Move::new(ksq, c, MoveFlag::Castle));
            }
        }
    }
}

fn push_promotions(out: &mut Vec<Move>, from: Square, to: Square) {
    for pt in [
        PieceType::Queen,
        PieceType::Rook,
        PieceType::Bishop,
        PieceType::Knight,
    ] {
        out.push(Move::new(from, to, MoveFlag::Promotion(pt)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_20_moves() {
        let b = Board::startpos();
        assert_eq!(b.legal_moves().len(), 20);
    }

    #[test]
    fn check_detection() {
        let b = Board::from_fen("4r2k/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(b.in_check());
        let b2 = Board::from_fen("4r2k/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        assert!(!b2.in_check());
    }

    #[test]
    fn cannot_move_into_check() {
        let b = Board::from_fen("4r2k/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let moves = b.legal_moves();
        for mv in &moves {
            assert_ne!(
                mv.to,
                Square::from_str("e2").unwrap(),
                "shoh e2 ga ketdi (hali ham shox)"
            );
        }
        assert!(moves
            .iter()
            .any(|m| m.to == Square::from_str("d1").unwrap()));
        assert!(moves
            .iter()
            .any(|m| m.to == Square::from_str("f1").unwrap()));
    }

    #[test]
    fn checkmate_no_moves() {
        let b = Board::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
            .unwrap();
        assert!(b.in_check());
        assert_eq!(b.legal_moves().len(), 0);
    }

    #[test]
    fn pin_aware_matches_reference() {
        let mut rng: u64 = 0x1234_5678_9abc_def1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..3000 {
            let mut b = Board::startpos();
            for _ in 0..60 {
                let mut fast = b.legal_moves();
                let mut refr = b.legal_moves_reference();
                fast.sort_by_key(|m| (m.from.0, m.to.0, format!("{:?}", m.flag)));
                refr.sort_by_key(|m| (m.from.0, m.to.0, format!("{:?}", m.flag)));
                assert_eq!(
                    fast.len(),
                    refr.len(),
                    "FEN {} : pin-aware {} vs ref {}",
                    b.to_fen(),
                    fast.len(),
                    refr.len()
                );
                for (a, c) in fast.iter().zip(refr.iter()) {
                    assert_eq!(
                        (a.from.0, a.to.0),
                        (c.from.0, c.to.0),
                        "FEN {} yurish farqi",
                        b.to_fen()
                    );
                }
                if fast.is_empty() {
                    break;
                }
                let idx = (next() as usize) % fast.len();
                b.make_move(fast[idx]);
                if b.halfmove_clock > 100 {
                    break;
                }
            }
        }
    }

    #[test]
    fn pinned_piece_cannot_move() {
        let b = Board::from_fen("4r2k/8/8/8/8/8/4B3/4K3 w - - 0 1").unwrap();
        let moves = b.legal_moves();
        for mv in &moves {
            if mv.from == Square::from_str("e2").unwrap() {
                panic!("bog'langan fil yurdi: {}", mv.to_uci());
            }
        }
    }
}
