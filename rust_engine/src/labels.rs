use crate::play::Game;
use crate::moves::Move;
use crate::board::Board;
use crate::replay::Sample;
use crate::encoding::move_to_action;
use crate::types::{Color, Piece, PieceType, Square};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    Cp(i32),
    Mate(i32),
}

const TEMPERATURE: f64 = 0.02;

fn win_chance(cp: f64, material: u32) -> f64 {
    let m = f64::from(material.clamp(17, 78)) / 58.0;
    let a = ((-37.450_518_76 * m + 121.191_015_39) * m - 132.787_835_73) * m + 420.705_766_92;
    let b = ((90.262_610_72 * m - 137.265_498_98) * m + 71.101_305_40) * m + 51.352_595_97;
    1.0 / (1.0 + ((1.0 - cp / 100.0) * a / b).exp())
}

fn material(board: &Board) -> u32 {
    [
        (PieceType::Pawn, 1),
        (PieceType::Knight, 3),
        (PieceType::Bishop, 3),
        (PieceType::Rook, 5),
        (PieceType::Queen, 9),
    ]
    .iter()
    .map(|&(p, v)| {
        let n = board.piece_bb(Color::White, p).count() + board.piece_bb(Color::Black, p).count();
        n * v
    })
    .sum()
}

impl Score {
    fn utility(self) -> f64 {
        match self {
            Score::Cp(cp) => 1.0 / (1.0 + (-0.003_682_08 * f64::from(cp)).exp()),
            Score::Mate(m) if m > 0 => 1.0 + 0.5 / (1.0 + f64::from(m)),
            Score::Mate(m) => -0.5 / (1.0 - f64::from(m)),
        }
    }

    fn wdl(self, material: u32) -> [f64; 3] {
        match self {
            Score::Cp(cp) => {
                let (w, l) = (
                    win_chance(f64::from(cp), material),
                    win_chance(-f64::from(cp), material),
                );
                [w, (1.0 - w - l).max(0.0), l]
            }
            Score::Mate(m) if m > 0 => [1.0, 0.0, 0.0],
            Score::Mate(_) => [0.0, 0.0, 1.0],
        }
    }
}

pub fn find_move(board: &Board, legal: &[Move], uci: &str) -> Option<Move> {
    let own = |s: &str| Square::from_str(s).and_then(|sq| board.piece_at(sq));
    let (from, to) = (uci.get(0..2)?, uci.get(2..4)?);
    let rook = Piece::new(board.turn, PieceType::Rook);
    let king = Piece::new(board.turn, PieceType::King);
    let fixed = if own(from) == Some(king) && own(to) == Some(rook) {
        let file = if to.as_bytes()[0] > from.as_bytes()[0] {
            'g'
        } else {
            'c'
        };
        format!("{from}{file}{}", &to[1..])
    } else {
        uci.to_string()
    };
    legal.iter().copied().find(|m| m.to_uci() == fixed)
}

pub fn sample(game: &Game, scored: &[(Move, Score)]) -> Option<Sample> {
    let board = &game.board;
    let mut moves: Vec<(u32, Score)> = Vec::with_capacity(scored.len());
    for &(mv, score) in scored {
        let action = move_to_action(&mv, board.turn == Color::Black) as u32;
        if moves.iter().all(|m| m.0 != action) {
            moves.push((action, score));
        }
    }
    let best = moves
        .iter()
        .map(|m| m.1)
        .max_by(|a, b| a.utility().total_cmp(&b.utility()))?;
    let weights: Vec<f64> = moves
        .iter()
        .map(|m| ((m.1.utility() - best.utility()) / TEMPERATURE).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let wdl = best.wdl(material(board));
    Some(Sample {
        policy: moves
            .iter()
            .zip(&weights)
            .map(|(m, w)| (m.0, (w / total) as f32))
            .collect(),
        z: (0..3).max_by(|&a, &b| wdl[a].total_cmp(&wdl[b]))? as u8,
        q: (wdl[0] - wdl[2]) as f32,
        plies_left: match best {
            Score::Cp(_) => 0,
            Score::Mate(m) if m > 0 => 2 * m as u32 - 1,
            Score::Mate(m) => 2 * m.unsigned_abs(),
        },
        history: game.board_history.iter().map(|b| b.mailbox).collect(),
        rep2: game.is_twofold(),
        rep3: game.is_threefold(),
        board: board.clone(),
    })
}
