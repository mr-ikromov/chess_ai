use crate::play::Game;
use rayon::prelude::*;
use crate::moves::Move;
use serde::Deserialize;
use crate::board::Board;
use crate::replay::Sample;
use std::io::{self, Write};
use crate::types::{Color, PieceType};
use crate::labels::{self, find_move, Score};

#[derive(Deserialize)]
struct Line<'a> {
    #[serde(borrow)]
    fen: &'a str,

    #[serde(borrow)]
    evals: Vec<Eval<'a>>,
}

#[derive(Deserialize)]
struct Eval<'a> {
    #[serde(borrow)]
    pvs: Vec<Pv<'a>>,
    depth: u32,
}

#[derive(Deserialize)]
struct Pv<'a> {
    cp: Option<i32>,
    mate: Option<i32>,

    #[serde(borrow)]
    line: &'a str,
}

fn is_standard(board: &Board, fen: &str) -> bool {
    let rights = fen.split(' ').nth(2).unwrap_or("-");
    let kept = board.to_fen();
    kept.split(' ').nth(2) == Some(rights)
        && [Color::White, Color::Black].iter().all(|&c| {
            let count = |p: PieceType| board.piece_bb(c, p).count();
            let total: u32 = PieceType::ALL.iter().map(|&p| count(p)).sum();
            count(PieceType::King) == 1 && count(PieceType::Pawn) <= 8 && total <= 16
        })
}

fn score_of(pv: &Pv, turn: Color) -> Option<Score> {
    let side = if turn == Color::White { 1 } else { -1 };
    match (pv.cp, pv.mate) {
        (_, Some(m)) if m != 0 => Some(Score::Mate(m * side)),
        (Some(cp), None) => Some(Score::Cp(cp * side)),
        _ => None,
    }
}

const DEPTH_RATIO: f64 = 0.7;
const MIN_DEPTH: u32 = 20;

fn pick_eval<'a, 'b>(evals: &'b [Eval<'a>]) -> Option<&'b Eval<'a>> {
    let deepest = evals
        .iter()
        .filter(|e| !e.pvs.is_empty())
        .map(|e| e.depth)
        .max()?;
    let need = deepest.min(MIN_DEPTH.max((f64::from(deepest) * DEPTH_RATIO).ceil() as u32));
    evals
        .iter()
        .filter(|e| !e.pvs.is_empty() && e.depth >= need)
        .max_by_key(|e| (e.pvs.len(), e.depth))
}

pub fn parse_line(line: &str) -> Option<Sample> {
    let row: Line = serde_json::from_str(line).ok()?;
    let board = Board::from_fen(row.fen).ok()?;
    if !is_standard(&board, row.fen) {
        return None;
    }
    let game = Game::from_board(board);
    if game.winner().is_some() {
        return None;
    }
    let eval = pick_eval(&row.evals)?;
    let legal = game.board.legal_moves();
    let scored: Vec<(Move, Score)> = eval
        .pvs
        .iter()
        .map(|pv| {
            let mv = find_move(&game.board, &legal, pv.line.split(' ').next()?)?;
            Some((mv, score_of(pv, game.board.turn)?))
        })
        .collect::<Option<_>>()?;
    labels::sample(&game, &scored)
}

pub struct EvalStream {
    decoder: zstd::stream::write::Decoder<'static, Vec<u8>>,
    tail: Vec<u8>,
}

impl EvalStream {
    pub fn new() -> io::Result<EvalStream> {
        let decoder = zstd::stream::write::Decoder::new(Vec::new())?;
        Ok(EvalStream {
            decoder,
            tail: Vec::new(),
        })
    }

    pub fn feed(&mut self, data: &[u8]) -> io::Result<(Vec<Sample>, usize)> {
        self.decoder.write_all(data)?;
        self.decoder.flush()?;
        self.tail.append(self.decoder.get_mut());
        let Some(end) = self.tail.iter().rposition(|&b| b == b'\n') else {
            return Ok((Vec::new(), 0));
        };
        let rest = self.tail.split_off(end + 1);
        let full = std::mem::replace(&mut self.tail, rest);
        let lines: Vec<&[u8]> = full
            .split(|&b| b == b'\n')
            .filter(|l| !l.is_empty())
            .collect();
        let samples: Vec<Sample> = lines
            .par_iter()
            .filter_map(|l| parse_line(std::str::from_utf8(l).ok()?))
            .collect();
        let skipped = lines.len() - samples.len();
        Ok((samples, skipped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uci(s: &Sample) -> Vec<(String, f32)> {
        let name = |a: u32| s.board.action_to_move(a).unwrap().to_uci();
        s.policy.iter().map(|&(a, p)| (name(a), p)).collect()
    }

    #[test]
    fn black_scores_are_flipped_and_softened() {
        let s = parse_line(
            r#"{"fen":"7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - -","evals":[
            {"pvs":[{"cp":-900,"line":"f7g7"}],"knodes":1,"depth":10},
            {"pvs":[{"cp":69,"line":"f7g7 e6e2"},{"cp":163,"line":"h8d8 d1e1"}],"knodes":9,"depth":46}]}"#,
        )
        .unwrap();
        s.check().unwrap();
        let p = uci(&s);
        assert_eq!(p[0].0, "f7g7");
        assert!(p[0].1 > 0.95 && p[1].1 > 0.0, "{p:?}");
        assert!(
            s.q < -0.05 && s.q > -0.6,
            "chuqurroq baho olinmadi: {}",
            s.q
        );
        assert_eq!((s.z, s.plies_left), (1, 0));
    }

    #[test]
    fn deep_enough_eval_with_more_variants_is_preferred() {
        let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -";
        let row = |evals: &str| parse_line(&format!(r#"{{"fen":"{fen}","evals":[{evals}]}}"#));
        let one = r#"{"pvs":[{"cp":30,"line":"f1b5"}],"knodes":9,"depth":50}"#;
        let three = r#"{"pvs":[{"cp":28,"line":"f1b5"},{"cp":25,"line":"f1c4"},
            {"cp":20,"line":"d2d4"}],"knodes":5,"depth":36}"#;
        let shallow = r#"{"pvs":[{"cp":40,"line":"f1b5"},{"cp":35,"line":"f1c4"},
            {"cp":30,"line":"d2d4"},{"cp":20,"line":"b1c3"},{"cp":10,"line":"f1e2"}],"knodes":1,"depth":34}"#;
        let s = row(&format!("{one},{three},{shallow}")).unwrap();
        s.check().unwrap();
        assert_eq!(
            uci(&s).len(),
            3,
            "chuqurligi yetarli 3 variantli baho olinmadi: {:?}",
            uci(&s)
        );
        assert_eq!(uci(&row(&format!("{one},{shallow}")).unwrap()).len(), 1);
        let low =
            r#"{"pvs":[{"cp":30,"line":"f1b5"},{"cp":25,"line":"f1c4"}],"knodes":1,"depth":12}"#;
        let lower = r#"{"pvs":[{"cp":30,"line":"f1b5"},{"cp":25,"line":"f1c4"},
            {"cp":20,"line":"d2d4"}],"knodes":1,"depth":11}"#;
        assert_eq!(uci(&row(&format!("{low},{lower}")).unwrap()).len(), 2);
    }

    #[test]
    fn mates_prefer_the_faster_win() {
        let s = parse_line(
            r#"{"fen":"6k1/6p1/8/4K3/4NN2/8/8/8 w - -","evals":[{"pvs":[
            {"mate":15,"line":"e5e6"},{"mate":18,"line":"e4d6"},{"cp":0,"line":"e5d5"}],"knodes":1,"depth":9}]}"#,
        )
        .unwrap();
        let p = uci(&s);
        assert_eq!((s.z, s.q, s.plies_left), (0, 1.0, 29));
        assert!(p[0].1 > p[1].1 && p[2].1 < 1e-6, "{p:?}");
        let lost = parse_line(
            r#"{"fen":"6k1/6p1/8/4K3/4NN2/8/8/8 b - -","evals":[{"pvs":[
            {"mate":3,"line":"g8f8"},{"mate":12,"line":"g8f7"}],"knodes":1,"depth":9}]}"#,
        )
        .unwrap();
        let p = uci(&lost);
        assert_eq!((lost.z, lost.q, lost.plies_left), (2, -1.0, 24));
        assert!(p[1].1 > p[0].1, "uzoqroq qarshilik tanlanmadi: {p:?}");
    }

    #[test]
    fn castling_and_bad_positions() {
        let line = |fen: &str, mv: &str| {
            format!(
                r#"{{"fen":"{fen}","evals":[{{"pvs":[{{"cp":10,"line":"{mv}"}}],"knodes":1,"depth":9}}]}}"#
            )
        };
        for (fen, raw, want) in [
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "e1h1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "e1a1", "e1c1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq -", "e8a8", "e8c8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "e1f1", "e1f1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "a1a8", "a1a8"),
        ] {
            assert_eq!(uci(&parse_line(&line(fen, raw)).unwrap())[0].0, want);
        }
        for (fen, mv) in [
            ("r3k2r/8/8/8/8/8/8/R2K3R w KQkq -", "d1e1"),
            ("4k3/8/8/8/8/8/8/4K3 w - -", "e1e2"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "e1e5"),
            ("4k3/8/8/8/8/8/PPPPPPPP/P3K3 w - -", "e1d1"),
        ] {
            assert!(parse_line(&line(fen, mv)).is_none(), "{fen} {mv}");
        }
        assert!(parse_line("{\"fen\":\"buzuq").is_none());
    }

    #[test]
    fn stream_gives_the_same_lessons_for_any_chunking() {
        let one = r#"{"fen":"6k1/6p1/8/4K3/4NN2/8/8/8 w - -","evals":[{"pvs":[{"mate":15,"line":"e5e6"}],"knodes":1,"depth":9}]}"#;
        let text = format!("{one}\nbuzuq\n").repeat(500);
        let packed = zstd::encode_all(text.as_bytes(), 3).unwrap();
        for size in [1usize, 7, 64, packed.len()] {
            let mut s = EvalStream::new().unwrap();
            let (mut good, mut bad) = (0, 0);
            for part in packed.chunks(size) {
                let (samples, skipped) = s.feed(part).unwrap();
                good += samples.len();
                bad += skipped;
            }
            assert_eq!((good, bad), (500, 500), "bo'lak {size}");
        }
        assert!(EvalStream::new()
            .unwrap()
            .feed(b"bu zstd emas, oddiy matn")
            .is_err());
    }
}
