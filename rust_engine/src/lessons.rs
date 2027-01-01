use rayon::prelude::*;
use crate::board::Board;
use crate::types::Color;
use crate::replay::Sample;
use crate::encoding::move_to_action;

pub struct Columns<'a> {
    pub fen_offsets: &'a [i32],
    pub fens: &'a [u8],
    pub move_lists: &'a [i32],
    pub move_offsets: &'a [i32],
    pub moves: &'a [u8],
    pub prob_lists: &'a [i32],
    pub probs: &'a [f32],
    pub values: &'a [f32],
    pub wdl: &'a [u8],
    pub mates: &'a [u16],
}

fn bounds(offsets: &[i32], i: usize) -> Option<std::ops::Range<usize>> {
    let start = usize::try_from(*offsets.get(i)?).ok()?;
    let end = usize::try_from(*offsets.get(i + 1)?).ok()?;
    (start <= end).then_some(start..end)
}

fn text<'a>(data: &'a [u8], offsets: &[i32], i: usize) -> Option<&'a str> {
    std::str::from_utf8(data.get(bounds(offsets, i)?)?).ok()
}

pub fn lesson(
    fen: &str,
    moves: &[&str],
    probs: &[f32],
    q: f32,
    z: u8,
    plies_left: u32,
) -> Option<Sample> {
    if moves.is_empty() || moves.len() != probs.len() {
        return None;
    }
    let board = Board::from_fen(fen).ok()?;
    let legal: Vec<_> = board
        .legal_moves()
        .into_iter()
        .map(|m| (m.to_uci(), m))
        .collect();
    let flip = board.turn == Color::Black;
    let policy = moves
        .iter()
        .zip(probs)
        .map(|(&uci, &p)| {
            let (_, mv) = legal.iter().find(|(name, _)| name == uci)?;
            Some((move_to_action(mv, flip) as u32, p))
        })
        .collect::<Option<Vec<_>>>()?;
    let sample = Sample {
        board,
        history: Vec::new(),
        rep2: false,
        rep3: false,
        policy,
        z,
        q,
        plies_left,
    };
    sample.check().ok()?;
    Some(sample)
}

fn row(c: &Columns, i: usize) -> Option<Sample> {
    let fen = text(c.fens, c.fen_offsets, i)?;
    let moves = bounds(c.move_lists, i)?
        .map(|j| text(c.moves, c.move_offsets, j))
        .collect::<Option<Vec<_>>>()?;
    let probs = c.probs.get(bounds(c.prob_lists, i)?)?;
    let plies_left = u32::from(*c.mates.get(i)?);
    lesson(
        fen,
        &moves,
        probs,
        *c.values.get(i)?,
        *c.wdl.get(i)?,
        plies_left,
    )
}

pub fn lessons(c: &Columns) -> (Vec<Sample>, usize) {
    let rows: Vec<Option<Sample>> = (0..c.values.len())
        .into_par_iter()
        .map(|i| row(c, i))
        .collect();
    let bad = rows.iter().filter(|r| r.is_none()).count();
    (rows.into_iter().flatten().collect(), bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Table {
        fen_offsets: Vec<i32>,
        fens: Vec<u8>,
        move_lists: Vec<i32>,
        move_offsets: Vec<i32>,
        moves: Vec<u8>,
        probs: Vec<f32>,
        values: Vec<f32>,
        wdl: Vec<u8>,
        mates: Vec<u16>,
    }

    impl Table {
        fn new(rows: &[(&str, &[(&str, f32)], f32, u8, u16)]) -> Table {
            let mut t = Table {
                fen_offsets: vec![0],
                fens: Vec::new(),
                move_lists: vec![0],
                move_offsets: vec![0],
                moves: Vec::new(),
                probs: Vec::new(),
                values: Vec::new(),
                wdl: Vec::new(),
                mates: Vec::new(),
            };
            for &(fen, policy, q, z, mate) in rows {
                t.fens.extend(fen.bytes());
                t.fen_offsets.push(t.fens.len() as i32);
                for &(uci, p) in policy {
                    t.moves.extend(uci.bytes());
                    t.move_offsets.push(t.moves.len() as i32);
                    t.probs.push(p);
                }
                t.move_lists.push(t.probs.len() as i32);
                t.values.push(q);
                t.wdl.push(z);
                t.mates.push(mate);
            }
            t
        }

        fn columns(&self) -> Columns<'_> {
            Columns {
                fen_offsets: &self.fen_offsets,
                fens: &self.fens,
                move_lists: &self.move_lists,
                move_offsets: &self.move_offsets,
                moves: &self.moves,
                prob_lists: &self.move_lists,
                probs: &self.probs,
                values: &self.values,
                wdl: &self.wdl,
                mates: &self.mates,
            }
        }
    }

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    const CASTLE: &str = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1";

    #[test]
    fn rows_become_samples_in_order() {
        let t = Table::new(&[
            (START, &[("e2e4", 0.75), ("d2d4", 0.25)], 0.1, 1, 0),
            (CASTLE, &[("e8g8", 0.5), ("e8c8", 0.5)], -1.0, 2, 7),
        ]);
        let (samples, bad) = lessons(&t.columns());
        assert_eq!((samples.len(), bad), (2, 0));
        let names = |s: &Sample| -> Vec<String> {
            s.policy
                .iter()
                .map(|&(a, _)| s.board.action_to_move(a).unwrap().to_uci())
                .collect()
        };
        assert_eq!(names(&samples[0]), ["e2e4", "d2d4"]);
        assert_eq!(names(&samples[1]), ["e8g8", "e8c8"]);
        assert_eq!(
            (samples[1].z, samples[1].q, samples[1].plies_left),
            (2, -1.0, 7)
        );
        assert!(samples
            .iter()
            .all(|s| s.history.is_empty() && !s.rep2 && !s.rep3));
    }

    #[test]
    fn bad_rows_are_counted_and_skipped() {
        let t = Table::new(&[
            (START, &[("e2e5", 1.0)], 0.0, 1, 0),
            (START, &[("e2e4", 0.5)], 0.0, 1, 0),
            (START, &[("e2e4", 1.0)], 0.0, 3, 0),
            (START, &[("e2e4", 1.0)], 1.5, 0, 0),
            ("buzuq", &[("e2e4", 1.0)], 0.0, 1, 0),
            (START, &[], 0.0, 1, 0),
            (START, &[("e2e4", 0.5), ("e2e4", 0.5)], 0.0, 1, 0),
            (START, &[("g1f3", 1.0)], 0.0, 1, 0),
        ]);
        let (samples, bad) = lessons(&t.columns());
        assert_eq!((samples.len(), bad), (1, 7));
    }

    #[test]
    fn broken_offsets_never_panic() {
        let t = Table::new(&[(START, &[("e2e4", 1.0)], 0.0, 1, 0)]);
        let mut c = t.columns();
        let wild = [0, 999];
        c.fen_offsets = &wild;
        assert_eq!((lessons(&c).0.len(), lessons(&c).1), (0, 1));
        let back = [5, 0];
        let mut c = t.columns();
        c.move_lists = &back;
        assert_eq!(lessons(&c).1, 1);
        let mut c = t.columns();
        c.wdl = &[];
        assert_eq!(lessons(&c).1, 1);
    }
}
