use rayon::prelude::*;
use crate::board::Board;
use crate::types::Color;
use crate::replay::Sample;
use crate::labels::find_move;
use crate::encoding::move_to_action;

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

pub fn open(data: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>, String> {
    if data.len() >= 4 && data[..4] == ZSTD_MAGIC {
        let raw = zstd::stream::decode_all(data).map_err(|e| format!("zstd: {e}"))?;
        Ok(std::borrow::Cow::Owned(raw))
    } else {
        Ok(std::borrow::Cow::Borrowed(data))
    }
}

pub fn record_ranges(bag: &[u8]) -> Result<Vec<(usize, usize)>, String> {
    if bag.len() < 8 {
        return Err("fayl juda qisqa".into());
    }
    let start = u64::from_le_bytes(bag[bag.len() - 8..].try_into().unwrap()) as usize;
    if start > bag.len() || !(bag.len() - start).is_multiple_of(8) {
        return Err(format!("indeks buzuq: boshi {start}, fayl {}", bag.len()));
    }
    let index = &bag[start..];
    let mut out = Vec::with_capacity(index.len() / 8);
    let mut prev = 0usize;
    for chunk in index.chunks_exact(8) {
        let end = i64::from_le_bytes(chunk.try_into().unwrap());
        if end < prev as i64 || end as usize > start {
            return Err(format!("yozuv chegarasi buzuq: {end}"));
        }
        out.push((prev, end as usize));
        prev = end as usize;
    }
    Ok(out)
}

fn varint(b: &[u8], i: &mut usize) -> Option<usize> {
    let (mut v, mut shift) = (0usize, 0);
    loop {
        let c = *b.get(*i)?;
        *i += 1;
        v |= ((c & 0x7f) as usize) << shift;
        if c < 0x80 {
            return Some(v);
        }
        shift += 7;
        if shift > 35 {
            return None;
        }
    }
}

pub fn decode(rec: &[u8]) -> Option<(&str, &str, f64)> {
    let mut i = 0;
    let n = varint(rec, &mut i)?;
    let fen = std::str::from_utf8(rec.get(i..i + n)?).ok()?;
    i += n;
    let n = varint(rec, &mut i)?;
    let uci = std::str::from_utf8(rec.get(i..i + n)?).ok()?;
    i += n;
    let wp = f64::from_be_bytes(rec.get(i..i + 8)?.try_into().ok()?);
    (i + 8 == rec.len() && wp.is_finite() && (0.0..=1.0).contains(&wp)).then_some((fen, uci, wp))
}

pub fn to_sample(fen: &str, uci: &str, wp: f64) -> Option<Sample> {
    let board = Board::from_fen(fen).ok()?;
    let legal = board.legal_moves();
    let mv = find_move(&board, &legal, uci)?;
    let action = move_to_action(&mv, board.turn == Color::Black) as u32;
    Some(Sample {
        board,
        history: Vec::new(),
        rep2: false,
        rep3: false,
        policy: vec![(action, 1.0)],
        z: 1,
        q: (2.0 * wp - 1.0).clamp(-1.0, 1.0) as f32,
        plies_left: 0,
    })
}

pub fn samples(bag: &[u8], ranges: &[(usize, usize)]) -> (Vec<Sample>, usize) {
    let parsed: Vec<Option<Sample>> = ranges
        .par_iter()
        .map(|&(a, b)| decode(&bag[a..b]).and_then(|(f, u, w)| to_sample(f, u, w)))
        .collect();
    let bad = parsed.iter().filter(|s| s.is_none()).count();
    (parsed.into_iter().flatten().collect(), bad)
}

pub fn load_chunked(
    data: &[u8],
    skip: usize,
    max: usize,
    chunk: usize,
    mut sink: impl FnMut(Vec<Sample>) -> Result<(), String>,
) -> Result<usize, String> {
    let bag = open(data)?;
    let ranges = record_ranges(&bag)?;
    let take = &ranges[skip.min(ranges.len())..skip.saturating_add(max).min(ranges.len())];
    let mut bad = 0;
    for part in take.chunks(chunk.max(1)) {
        let (s, b) = samples(&bag, part);
        bad += b;
        sink(s)?;
    }
    Ok(bad)
}

#[cfg(test)]
pub fn load(data: &[u8], skip: usize, max: usize) -> Result<(Vec<Sample>, usize), String> {
    let mut all = Vec::new();
    let bad = load_chunked(data, skip, max, usize::MAX, |s| {
        all.extend(s);
        Ok(())
    })?;
    Ok((all, bad))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(fen: &str, uci: &str, wp: f64) -> Vec<u8> {
        let mut r = vec![fen.len() as u8];
        r.extend(fen.as_bytes());
        r.push(uci.len() as u8);
        r.extend(uci.as_bytes());
        r.extend(wp.to_be_bytes());
        r
    }

    fn bag(records: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut ends = Vec::new();
        for r in records {
            out.extend(r);
            ends.push(out.len() as i64);
        }
        for e in ends {
            out.extend(e.to_le_bytes());
        }
        out
    }

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    #[test]
    fn records_become_one_move_samples_with_move_value() {
        let black = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
        let data = bag(&[record(START, "e2e4", 0.53), record(black, "e7e5", 0.25)]);
        let (s, bad) = load(&data, 0, usize::MAX).unwrap();
        assert_eq!((s.len(), bad), (2, 0));
        for (sample, (uci, q)) in s.iter().zip([("e2e4", 0.06f32), ("e7e5", -0.5)]) {
            assert_eq!(sample.policy.len(), 1);
            let mv = sample.board.action_to_move(sample.policy[0].0).unwrap();
            assert_eq!(mv.to_uci(), uci);
            assert!((sample.q - q).abs() < 1e-5, "{} != {q}", sample.q);
            sample.check().unwrap();
        }
    }

    #[test]
    fn castling_and_promotion_moves_are_found() {
        let castle = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        let promo = "8/P6k/8/8/8/8/8/K7 w - - 0 1";
        let data = bag(&[record(castle, "e1g1", 0.6), record(promo, "a7a8q", 0.99)]);
        let (s, bad) = load(&data, 0, usize::MAX).unwrap();
        assert_eq!((s.len(), bad), (2, 0));
        assert_eq!(
            s[0].board
                .action_to_move(s[0].policy[0].0)
                .unwrap()
                .to_uci(),
            "e1g1"
        );
        assert_eq!(
            s[1].board
                .action_to_move(s[1].policy[0].0)
                .unwrap()
                .to_uci(),
            "a7a8q"
        );
    }

    #[test]
    fn illegal_or_broken_records_are_counted_not_loaded() {
        let mut broken = record(START, "e2e4", 0.5);
        broken.pop();
        let data = bag(&[
            record(START, "e2e5", 0.5),
            broken,
            record(START, "g1f3", 1.5),
            record(START, "g1f3", 0.5),
        ]);
        let (s, bad) = load(&data, 0, usize::MAX).unwrap();
        assert_eq!((s.len(), bad), (1, 3));
    }

    #[test]
    fn skip_max_and_zstd_copy() {
        let recs: Vec<_> = ["e2e4", "d2d4", "g1f3", "c2c4"]
            .iter()
            .map(|m| record(START, m, 0.5))
            .collect();
        let data = bag(&recs);
        let packed = zstd::stream::encode_all(&data[..], 3).unwrap();
        for d in [&data, &packed] {
            let (s, _) = load(d, 1, 2).unwrap();
            let got: Vec<_> = s
                .iter()
                .map(|x| x.board.action_to_move(x.policy[0].0).unwrap().to_uci())
                .collect();
            assert_eq!(got, ["d2d4", "g1f3"]);
        }
        assert_eq!(load(&data, 10, 5).unwrap().0.len(), 0);
        assert!(load(&data[..data.len() - 3], 0, 9).is_err());
        let mut sizes = Vec::new();
        load_chunked(&data, 0, usize::MAX, 3, |s| {
            sizes.push(s.len());
            Ok(())
        })
        .unwrap();
        assert_eq!(sizes, [3, 1]);
    }
}
