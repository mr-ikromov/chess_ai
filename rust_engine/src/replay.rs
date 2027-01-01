use std::fs;
use rayon::prelude::*;
use std::io::{self, Write};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use crate::board::{Board, CastlingRights};
use crate::types::{Color, Piece, PieceType, Square};
use crate::encoding::{mirror_actions, Mailbox, ACTION_SIZE, HISTORY_STEPS, INPUT_SIZE};

pub const FORMAT: u32 = 1;
const MAGIC: &[u8; 8] = b"CHESSRPL";
const HEADER: usize = 8 + 4 + 4 + 8 + 8;
const NO_EP: u8 = 64;

pub const SOURCES: usize = 5;
pub const SOURCE_NAMES: [&str; SOURCES] = ["selfplay", "teacher", "stockfish", "tablebase", "av"];
const PRUNABLE: [bool; SOURCES] = [true, false, false, true, true];
const PERSIST: [bool; SOURCES] = [true, false, true, true, false];

#[derive(Clone, Debug)]
pub struct Sample {
    pub board: Board,
    pub history: Vec<Mailbox>,
    pub rep2: bool,
    pub rep3: bool,
    pub policy: Vec<(u32, f32)>,
    pub z: u8,
    pub q: f32,
    pub plies_left: u32,
}

fn piece_code(p: Option<Piece>) -> u8 {
    p.map_or(0, |p| {
        1 + p.color.index() as u8 * 6 + p.piece_type.index() as u8
    })
}

fn code_piece(c: u8) -> Option<Option<Piece>> {
    match c {
        0 => Some(None),
        1..=12 => {
            let color = if c <= 6 { Color::White } else { Color::Black };
            Some(Some(Piece::new(
                color,
                PieceType::ALL[(c as usize - 1) % 6],
            )))
        }
        _ => None,
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }
}

impl Sample {
    pub fn check(&self) -> Result<(), String> {
        for c in [Color::White, Color::Black] {
            if self.board.piece_bb(c, PieceType::King).count() != 1 {
                return Err("har tomonda bitta shoh bo'lishi kerak".into());
            }
        }
        if self.z > 2 || !self.q.is_finite() || self.q.abs() > 1.0 + 1e-4 {
            return Err(format!("natija noto'g'ri: z={} q={}", self.z, self.q));
        }
        if self.history.len() > HISTORY_STEPS {
            return Err(format!("tarix juda uzun: {}", self.history.len()));
        }
        let mut legal = self.board.legal_actions();
        if legal.is_empty() {
            return Err("qonuniy yurish yo'q".into());
        }
        legal.sort_unstable();
        let mut seen: Vec<u32> = self.policy.iter().map(|p| p.0).collect();
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err("yurish takrorlangan".into());
        }
        if let Some(a) = seen.iter().find(|a| legal.binary_search(a).is_err()) {
            return Err(format!("{a} qonuniy yurish emas: {}", self.board.to_fen()));
        }
        let sum: f32 = self.policy.iter().map(|p| p.1).sum();
        if self.policy.iter().any(|p| !p.1.is_finite() || p.1 < 0.0) || (sum - 1.0).abs() > 1e-2 {
            return Err(format!("yurish ehtimollari yig'indisi 1 emas: {sum}"));
        }
        Ok(())
    }

    pub fn pack(&self) -> Box<[u8]> {
        let b = &self.board;
        let hist = self.history.len().min(HISTORY_STEPS);
        let top = self.policy.iter().map(|p| p.1).fold(0.0f32, f32::max);
        let policy: Vec<(u16, u16)> = self
            .policy
            .iter()
            .filter(|p| p.1 > 0.0)
            .map(|&(a, p)| (a as u16, ((p / top * 65535.0).round() as u16).max(1)))
            .collect();
        let mut out = Vec::with_capacity(96 + 4 * policy.len());
        out.push(
            (b.turn == Color::Black) as u8
                | (self.rep2 as u8) << 1
                | (self.rep3 as u8) << 2
                | self.z << 3,
        );
        out.push(b.castling.0 & 15 | (hist as u8) << 4);
        out.push(b.ep_square.map_or(NO_EP, |s| s.0));
        out.push(policy.len() as u8);
        for v in [b.halfmove_clock, b.fullmove_number, self.plies_left] {
            out.extend((v.min(u16::MAX as u32) as u16).to_le_bytes());
        }
        out.extend(self.q.to_le_bytes());
        for pair in b.mailbox.chunks_exact(2) {
            out.push(piece_code(pair[0]) | piece_code(pair[1]) << 4);
        }
        let mut newer = &b.mailbox;
        for old in &self.history[..hist] {
            let at = out.len();
            out.push(0);
            for sq in 0..64 {
                if old[sq] != newer[sq] {
                    out.push(sq as u8);
                    out.push(piece_code(old[sq]));
                    out[at] += 1;
                }
            }
            newer = old;
        }
        for (a, w) in policy {
            out.extend(a.to_le_bytes());
            out.extend(w.to_le_bytes());
        }
        out.into_boxed_slice()
    }

    pub fn unpack(bytes: &[u8]) -> Option<Sample> {
        let mut r = Reader(bytes);
        let flags = r.u8()?;
        let packed = r.u8()?;
        let ep = r.u8()?;
        let n_policy = r.u8()? as usize;
        let z = flags >> 3;
        if z > 2 || ep > NO_EP || (packed >> 4) as usize > HISTORY_STEPS {
            return None;
        }
        let mut board = Board::empty();
        board.halfmove_clock = r.u16()? as u32;
        board.fullmove_number = r.u16()? as u32;
        let plies_left = r.u16()? as u32;
        let q = f32::from_le_bytes(r.take(4)?.try_into().ok()?);
        for (i, &byte) in r.take(32)?.iter().enumerate() {
            for (k, code) in [byte & 15, byte >> 4].into_iter().enumerate() {
                if let Some(p) = code_piece(code)? {
                    board.put_piece(Square::new((i * 2 + k) as u8), p);
                }
            }
        }
        board.turn = if flags & 1 == 1 {
            Color::Black
        } else {
            Color::White
        };
        board.castling = CastlingRights(packed & 15);
        board.ep_square = (ep != NO_EP).then(|| Square::new(ep));
        let mut history = Vec::with_capacity((packed >> 4) as usize);
        let mut cur = board.mailbox;
        for _ in 0..packed >> 4 {
            for _ in 0..r.u8()? {
                let sq = r.u8()? as usize;
                *cur.get_mut(sq)? = code_piece(r.u8()?)?;
            }
            history.push(cur);
        }
        let mut policy = Vec::with_capacity(n_policy);
        for _ in 0..n_policy {
            let (a, w) = (r.u16()? as u32, r.u16()? as f32);
            if a as usize >= ACTION_SIZE {
                return None;
            }
            policy.push((a, w));
        }
        let sum: f32 = policy.iter().map(|p| p.1).sum();
        if sum <= 0.0 || !r.0.is_empty() {
            return None;
        }
        policy.iter_mut().for_each(|p| p.1 /= sum);
        board.recompute_zobrist();
        Some(Sample {
            board,
            history,
            rep2: flags & 2 != 0,
            rep3: flags & 4 != 0,
            policy,
            z,
            q,
            plies_left,
        })
    }

    pub fn mirrored(&self) -> Option<Sample> {
        if self.board.castling.0 != 0 {
            return None;
        }
        let flip = |m: &Mailbox| -> Mailbox { std::array::from_fn(|sq| m[sq ^ 7]) };
        let mut board = Board::empty();
        for (sq, p) in flip(&self.board.mailbox).into_iter().enumerate() {
            if let Some(p) = p {
                board.put_piece(Square::new(sq as u8), p);
            }
        }
        board.turn = self.board.turn;
        board.ep_square = self.board.ep_square.map(|s| Square::new(s.0 ^ 7));
        board.halfmove_clock = self.board.halfmove_clock;
        board.fullmove_number = self.board.fullmove_number;
        board.recompute_zobrist();
        let table = mirror_actions();
        Some(Sample {
            board,
            history: self.history.iter().map(flip).collect(),
            policy: self
                .policy
                .iter()
                .map(|&(a, p)| (table[a as usize] as u32, p))
                .collect(),
            ..*self
        })
    }
}

fn mix(seed: u64, i: u64) -> u64 {
    let mut z = seed.wrapping_add(i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(x: u64) -> f64 {
    (x >> 11) as f64 / (1u64 << 53) as f64
}

pub struct Batch {
    pub x: Vec<f32>,
    pub pi: Vec<f32>,
    pub legal: Vec<u8>,
    pub z: Vec<i64>,
    pub q: Vec<f32>,
    pub plies_left: Vec<f32>,
    pub source: Vec<u8>,
}

#[derive(Clone, Debug)]
struct Chunk {
    path: PathBuf,
    seq: u64,
    rank: usize,
    source: usize,
    bytes: u64,
}

#[derive(Default, Debug)]
pub struct LoadReport {
    pub loaded: [usize; SOURCES],
    pub corrupt: Vec<String>,
    pub foreign: Vec<String>,
}

pub struct Replay {
    rings: [VecDeque<Box<[u8]>>; SOURCES],
    caps: [usize; SOURCES],
    unsaved: [usize; SOURCES],
    chunks: Vec<Chunk>,
    next_seq: u64,
}

impl Replay {
    pub fn new(caps: [usize; SOURCES]) -> Replay {
        Replay {
            rings: Default::default(),
            caps,
            unsaved: [0; SOURCES],
            chunks: Vec::new(),
            next_seq: 1,
        }
    }

    pub fn len(&self, source: usize) -> usize {
        self.rings[source].len()
    }

    pub fn is_empty(&self) -> bool {
        self.rings.iter().all(|r| r.is_empty())
    }

    pub fn bytes(&self) -> usize {
        self.rings
            .iter()
            .flatten()
            .map(|b| b.len() + std::mem::size_of::<Box<[u8]>>())
            .sum()
    }

    pub fn get(&self, source: usize, i: usize) -> Option<Sample> {
        Sample::unpack(self.rings[source].get(i)?)
    }

    pub fn push(&mut self, source: usize, samples: &[Sample]) -> Result<(), String> {
        if self.caps[source] == 0 {
            return Err(format!("{} uchun joy ajratilmagan", SOURCE_NAMES[source]));
        }
        let packed: Vec<Box<[u8]>> = samples
            .par_iter()
            .map(|s| s.check().map(|_| s.pack()))
            .collect::<Result<_, _>>()?;
        let n = packed.len();
        self.append(source, packed);
        self.unsaved[source] = (self.unsaved[source] + n).min(self.rings[source].len());
        Ok(())
    }

    fn append(&mut self, source: usize, packed: Vec<Box<[u8]>>) {
        let ring = &mut self.rings[source];
        ring.extend(packed);
        let extra = ring.len().saturating_sub(self.caps[source]);
        ring.drain(..extra);
    }

    pub fn capacity(&self, source: usize) -> usize {
        self.caps[source]
    }

    pub fn set_capacity(&mut self, source: usize, cap: usize) {
        self.caps[source] = cap;
        let ring = &mut self.rings[source];
        let extra = ring.len().saturating_sub(cap);
        ring.drain(..extra);
        self.unsaved[source] = self.unsaved[source].min(ring.len());
    }

    pub fn batch(
        &self,
        counts: [usize; SOURCES],
        seed: u64,
        mirror: f64,
        hide: f64,
    ) -> Result<Batch, String> {
        let n: usize = counts.iter().sum();
        let mut source = Vec::with_capacity(n);
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 && self.rings[s].is_empty() {
                return Err(format!("{} manbasi bo'sh", SOURCE_NAMES[s]));
            }
            source.extend(std::iter::repeat_n(s as u8, c));
        }
        let mut b = Batch {
            x: vec![0.0; n * INPUT_SIZE],
            pi: vec![0.0; n * ACTION_SIZE],
            legal: vec![0; n * ACTION_SIZE],
            z: vec![0; n],
            q: vec![0.0; n],
            plies_left: vec![0.0; n],
            source,
        };
        b.x.par_chunks_mut(INPUT_SIZE)
            .zip(b.pi.par_chunks_mut(ACTION_SIZE))
            .zip(b.legal.par_chunks_mut(ACTION_SIZE))
            .zip(b.z.par_iter_mut())
            .zip(b.q.par_iter_mut())
            .zip(b.plies_left.par_iter_mut())
            .zip(b.source.par_iter())
            .enumerate()
            .try_for_each(|(i, ((((((x, pi), legal), z), q), left), &src))| {
                let s = mix(seed, i as u64);
                let ring = &self.rings[src as usize];
                let at = ((mix(s, 0) as u128 * ring.len() as u128) >> 64) as usize;
                let mut sample = Sample::unpack(&ring[at]).ok_or("yozuv buzuq")?;
                if unit(mix(s, 1)) < mirror {
                    sample = sample.mirrored().unwrap_or(sample);
                }
                let hidden = !sample.rep2 && !sample.rep3 && unit(mix(s, 2)) < hide;
                let shown = if hidden { &[] } else { &sample.history[..] };
                sample
                    .board
                    .encode_into(shown.iter(), sample.rep2, sample.rep3, x);
                for &(a, p) in &sample.policy {
                    pi[a as usize] = p;
                }
                for a in sample.board.legal_actions() {
                    legal[a as usize] = 1;
                }
                *z = sample.z as i64;
                *q = sample.q;
                *left = sample.plies_left as f32;
                Ok::<(), String>(())
            })?;
        Ok(b)
    }

    pub fn save(&mut self, dir: &Path, rank: usize, max_bytes: u64) -> io::Result<usize> {
        fs::create_dir_all(dir)?;
        let mut written = 0;
        for (source, &persist) in PERSIST.iter().enumerate() {
            let n = self.unsaved[source];
            if n == 0 || !persist {
                self.unsaved[source] = 0;
                continue;
            }
            let ring = &self.rings[source];
            let data = chunk_bytes(source, ring.range(ring.len() - n..));
            let seq = self.next_seq;
            let path = dir.join(chunk_name(seq, rank, source));
            write_atomic(&path, &data)?;
            self.next_seq += 1;
            self.unsaved[source] = 0;
            self.chunks.push(Chunk {
                path,
                seq,
                rank,
                source,
                bytes: data.len() as u64,
            });
            written += n;
        }
        let mut total: u64 = self
            .chunks
            .iter()
            .filter(|c| PRUNABLE[c.source])
            .map(|c| c.bytes)
            .sum();
        while total > max_bytes {
            let Some(i) = self.chunks.iter().position(|c| PRUNABLE[c.source]) else {
                break;
            };
            fs::remove_file(&self.chunks[i].path)?;
            total -= self.chunks.remove(i).bytes;
        }
        Ok(written)
    }

    pub fn load(&mut self, dir: &Path, rank: usize, world: usize) -> io::Result<LoadReport> {
        let mut report = LoadReport::default();
        if !dir.exists() {
            return Ok(report);
        }
        let mut all: Vec<Chunk> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".tmp") && name.contains(&format!("-r{rank}-")) {
                fs::remove_file(entry.path())?;
                continue;
            }
            if let Some((seq, r, source)) = parse_name(&name) {
                let bytes = entry.metadata()?.len();
                all.push(Chunk {
                    path: entry.path(),
                    seq,
                    rank: r,
                    source,
                    bytes,
                });
            }
        }
        all.sort_by_key(|c| (c.seq, c.rank));
        self.next_seq = self.next_seq.max(all.last().map_or(1, |c| c.seq + 1));
        for source in (0..SOURCES).filter(|&s| PERSIST[s]) {
            let mine: Vec<Chunk> = all
                .iter()
                .filter(|c| c.source == source)
                .enumerate()
                .filter(|(i, _)| i % world.max(1) == rank)
                .map(|(_, c)| c.clone())
                .collect();
            let mut parts: Vec<Vec<Box<[u8]>>> = Vec::new();
            let mut have = 0;
            for chunk in mine.into_iter().rev() {
                if have >= self.caps[source] {
                    self.chunks.push(chunk);
                    continue;
                }
                match read_chunk(&chunk.path, source) {
                    Ok(records) => {
                        have += records.len();
                        parts.push(records);
                        self.chunks.push(chunk);
                    }
                    Err(e) if e.kind() == io::ErrorKind::Unsupported => {
                        report
                            .foreign
                            .push(format!("{}: {e}", chunk.path.display()));
                    }
                    Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                        let mut bad = chunk.path.clone().into_os_string();
                        bad.push(".buzuq");
                        fs::rename(&chunk.path, bad)?;
                        report
                            .corrupt
                            .push(format!("{}: {e}", chunk.path.display()));
                    }
                    Err(e) => return Err(e),
                }
            }
            for part in parts.into_iter().rev() {
                self.append(source, part);
            }
            report.loaded[source] = self.rings[source].len();
        }
        self.chunks.sort_by_key(|c| (c.seq, c.rank));
        Ok(report)
    }
}

impl Replay {
    pub fn ingest(&mut self, path: &Path) -> io::Result<usize> {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (_, _, source) = parse_name(&name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name}: bo'lak nomi emas"),
            )
        })?;
        if self.caps[source] == 0 {
            return Ok(0);
        }
        let records = read_chunk(path, source)?;
        let n = records.len();
        self.append(source, records);
        self.unsaved[source] = (self.unsaved[source] + n).min(self.rings[source].len());
        Ok(n)
    }
}

pub fn count_records(dir: &Path) -> io::Result<[usize; SOURCES]> {
    use std::io::Read;
    let mut out = [0; SOURCES];
    if !dir.exists() {
        return Ok(out);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let Some((_, _, source)) = parse_name(&entry.file_name().to_string_lossy()) else {
            continue;
        };
        let mut head = [0u8; 16];
        let complete = fs::File::open(entry.path())?.read_exact(&mut head).is_ok();
        if complete && &head[..8] == MAGIC && head[8..12] == FORMAT.to_le_bytes() {
            out[source] += u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
        }
    }
    Ok(out)
}

fn chunk_name(seq: u64, rank: usize, source: usize) -> String {
    format!("{seq:010}-r{rank}-{}.chunk", SOURCE_NAMES[source])
}

fn parse_name(name: &str) -> Option<(u64, usize, usize)> {
    let mut parts = name.strip_suffix(".chunk")?.splitn(3, '-');
    let seq = parts.next()?.parse().ok()?;
    let rank = parts.next()?.strip_prefix('r')?.parse().ok()?;
    let source = parts.next()?;
    Some((seq, rank, SOURCE_NAMES.iter().position(|&s| s == source)?))
}

fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn chunk_bytes<'a>(source: usize, records: impl Iterator<Item = &'a Box<[u8]>>) -> Vec<u8> {
    let mut payload = vec![source as u8];
    let mut count = 0u32;
    for r in records {
        payload.extend((r.len() as u16).to_le_bytes());
        payload.extend_from_slice(r);
        count += 1;
    }
    let mut out = Vec::with_capacity(HEADER + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend(FORMAT.to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend((payload.len() as u64).to_le_bytes());
    out.extend(checksum(&payload).to_le_bytes());
    out.extend(payload);
    out
}

fn read_chunk(path: &Path, source: usize) -> io::Result<Vec<Box<[u8]>>> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let data = fs::read(path)?;
    let mut r = Reader(&data);
    if r.take(8) != Some(MAGIC) {
        return Err(bad("bu fayl pozitsiya bo'lagi emas"));
    }
    let head = r.take(HEADER - 8).ok_or_else(|| bad("fayl kesilgan"))?;
    let format = u32::from_le_bytes(head[0..4].try_into().unwrap());
    if format != FORMAT {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("{format}-versiya, bu kod {FORMAT}-versiyani o'qiydi"),
        ));
    }
    let count = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(head[8..16].try_into().unwrap());
    let sum = u64::from_le_bytes(head[16..24].try_into().unwrap());
    if r.0.len() as u64 != len {
        return Err(bad("fayl kesilgan"));
    }
    if checksum(r.0) != sum {
        return Err(bad("nazorat yig'indisi mos emas"));
    }
    if r.u8() != Some(source as u8) {
        return Err(bad("manba fayl nomiga mos emas"));
    }
    let mut out: Vec<Box<[u8]>> = Vec::with_capacity(count.min(data.len()));
    while !r.0.is_empty() {
        let n = r.u16().ok_or_else(|| bad("yozuv kesilgan"))? as usize;
        out.push(Box::from(r.take(n).ok_or_else(|| bad("yozuv kesilgan"))?));
    }
    if out.len() != count || !out.par_iter().all(|b| Sample::unpack(b).is_some()) {
        return Err(bad("yozuv buzuq"));
    }
    Ok(out)
}

fn write_atomic(path: &Path, data: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::Game;
    use crate::encoding::move_to_action;

    fn samples(games: u64, seed: u64) -> Vec<(Game, Sample)> {
        let mut out = Vec::new();
        for g in 0..games {
            let mut game = Game::new();
            let mut k = 0;
            while game.winner().is_none() {
                let legal = game.legal_actions();
                let r = mix(seed ^ g, k);
                let raw: Vec<f32> = legal
                    .iter()
                    .enumerate()
                    .map(|(i, _)| (mix(r, i as u64) % 100) as f32)
                    .collect();
                let sum: f32 = raw.iter().sum::<f32>().max(1.0);
                let mut policy: Vec<(u32, f32)> = legal
                    .iter()
                    .zip(&raw)
                    .map(|(&a, &p)| (a, p / sum))
                    .collect();
                if raw.iter().all(|&p| p == 0.0) {
                    policy[0].1 = 1.0;
                }
                out.push((
                    game.clone(),
                    Sample {
                        board: game.board.clone(),
                        history: game.board_history.iter().map(|b| b.mailbox).collect(),
                        rep2: game.is_twofold(),
                        rep3: game.is_threefold(),
                        policy,
                        z: (r % 3) as u8,
                        q: unit(r) as f32 * 2.0 - 1.0,
                        plies_left: (r % 500) as u32,
                    },
                ));
                game.apply(legal[(r >> 7) as usize % legal.len()]).unwrap();
                k += 1;
            }
        }
        out
    }

    fn only(samples: &[(Game, Sample)]) -> Vec<Sample> {
        samples.iter().map(|s| s.1.clone()).collect()
    }

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("chess-replay-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn packing_is_lossless_and_small() {
        let all = samples(12, 1);
        let mut total = 0;
        let mut repeats = 0;
        for (game, s) in &all {
            let bytes = s.pack();
            total += bytes.len();
            let u = Sample::unpack(&bytes).expect("o'qilmadi");
            assert_eq!(u.board.to_fen(), s.board.to_fen());
            assert_eq!(u.board.zobrist, s.board.zobrist_hash());
            assert_eq!(u.history, s.history);
            assert_eq!(
                (u.rep2, u.rep3, u.z, u.q, u.plies_left),
                (s.rep2, s.rep3, s.z, s.q, s.plies_left)
            );
            let want: Vec<_> = s.policy.iter().filter(|p| p.1 > 0.0).collect();
            assert_eq!(u.policy.len(), want.len());
            for (a, b) in u.policy.iter().zip(want) {
                assert_eq!(a.0, b.0);
                assert!((a.1 - b.1).abs() < 1e-4, "{} va {}", a.1, b.1);
            }
            let mut x = vec![0.0; INPUT_SIZE];
            u.board
                .encode_into(u.history.iter(), u.rep2, u.rep3, &mut x);
            assert_eq!(x, game.encode());
            repeats += s.rep2 as usize;
        }
        assert!(repeats > 0, "sinovda takroriy pozitsiya uchramadi");
        assert!(
            total / all.len() < 260,
            "o'rtacha {} bayt",
            total / all.len()
        );
    }

    #[test]
    fn mirror_matches_the_move_generator() {
        let mut checked = 0;
        let mut ep = 0;
        let mut all = only(&samples(30, 5));
        for fen in [
            "8/P6k/8/8/8/8/p6K/8 w - - 0 1",
            "1n5k/P1P5/8/8/8/8/8/K7 w - - 0 1",
            "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let policy = vec![(board.legal_actions()[0], 1.0)];
            let (history, z, q) = (vec![], 1, 0.0);
            all.push(Sample {
                board,
                history,
                rep2: false,
                rep3: false,
                policy,
                z,
                q,
                plies_left: 0,
            });
        }
        for s in all {
            let Some(m) = s.mirrored() else {
                assert_ne!(s.board.castling.0, 0);
                continue;
            };
            checked += 1;
            ep += s.board.ep_square.is_some() as usize;
            m.check().unwrap();
            let table = mirror_actions();
            let mut want: Vec<u32> = s
                .board
                .legal_actions()
                .iter()
                .map(|&a| table[a as usize] as u32)
                .collect();
            let mut got = m.board.legal_actions();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "{}", s.board.to_fen());
            for mv in s.board.legal_moves() {
                let a = move_to_action(&mv, s.board.turn == Color::Black);
                let mm = m.board.action_to_move(table[a] as u32).unwrap();
                assert_eq!((mm.from.0, mm.to.0), (mv.from.0 ^ 7, mv.to.0 ^ 7));
                assert_eq!(mm.promotion(), mv.promotion());
            }
            let back = m.mirrored().unwrap();
            assert_eq!(back.board.to_fen(), s.board.to_fen());
            assert_eq!(back.history, s.history);
            assert_eq!(back.policy, s.policy);
        }
        assert!(
            checked > 500 && ep > 0,
            "kam tekshirildi: {checked}, ep {ep}"
        );
    }

    #[test]
    fn bad_records_are_refused() {
        let good = samples(1, 3)[20].1.clone();
        assert!(good.check().is_ok());
        type Spoil = Box<dyn Fn(&mut Sample)>;
        let cases: Vec<(&str, Spoil)> = vec![
            (
                "noqonuniy yurish",
                Box::new(|s| s.policy = vec![(4671, 1.0)]),
            ),
            (
                "yig'indi",
                Box::new(|s| s.policy.iter_mut().for_each(|p| p.1 *= 0.5)),
            ),
            ("bo'sh", Box::new(|s| s.policy.clear())),
            ("manfiy", Box::new(|s| s.policy[0].1 = -0.1)),
            (
                "takror",
                Box::new(|s| {
                    let a = s.policy[0].0;
                    s.policy = vec![(a, 0.5), (a, 0.5)];
                }),
            ),
            ("z", Box::new(|s| s.z = 3)),
            ("q", Box::new(|s| s.q = f32::NAN)),
            ("q katta", Box::new(|s| s.q = 1.5)),
            (
                "mat",
                Box::new(|s| {
                    s.board = Board::from_fen(
                        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
                    )
                    .unwrap()
                }),
            ),
        ];
        for (name, spoil) in cases {
            let mut s = good.clone();
            spoil(&mut s);
            let mut r = Replay::new([100; SOURCES]);
            assert!(
                r.push(0, &[good.clone(), s]).is_err(),
                "{name} qabul qilindi"
            );
            assert!(r.is_empty(), "{name}: qisman qo'shildi");
        }
    }

    #[test]
    fn ring_keeps_the_newest() {
        let all = only(&samples(3, 9));
        let mut r = Replay::new([50; SOURCES]);
        for part in all.chunks(37) {
            r.push(0, part).unwrap();
        }
        assert_eq!(r.len(0), 50);
        for i in 0..50 {
            let want = &all[all.len() - 50 + i];
            assert_eq!(r.get(0, i).unwrap().board.to_fen(), want.board.to_fen());
        }
        assert_eq!(r.len(1), 0);
    }

    #[test]
    fn shrinking_capacity_drops_the_oldest_and_growing_keeps_all() {
        let all = only(&samples(3, 9));
        let mut r = Replay::new([50; SOURCES]);
        r.push(0, &all[..50]).unwrap();
        r.set_capacity(0, 20);
        assert_eq!(r.len(0), 20);
        assert_eq!(r.get(0, 0).unwrap().board.to_fen(), all[30].board.to_fen());
        r.set_capacity(0, 100);
        r.push(0, &all[50..]).unwrap();
        assert_eq!(r.len(0), (20 + all.len() - 50).min(100));
        assert_eq!(
            r.get(0, r.len(0) - 1).unwrap().board.to_fen(),
            all.last().unwrap().board.to_fen()
        );
    }

    #[test]
    fn ingest_adds_another_process_chunks_once_and_keeps_them() {
        let all = only(&samples(3, 9));
        let actor_dir = tmpdir("ingest-actor");
        let mut actor = Replay::new([1000; SOURCES]);
        actor.push(0, &all[..40]).unwrap();
        actor.save(&actor_dir, 7, u64::MAX).unwrap();
        actor.push(0, &all[40..70]).unwrap();
        actor.save(&actor_dir, 7, u64::MAX).unwrap();
        let mut learner = Replay::new([1000; SOURCES]);
        let mut n = 0;
        for f in files(&actor_dir) {
            n += learner.ingest(&actor_dir.join(f)).unwrap();
        }
        assert_eq!((n, learner.len(0)), (70, 70));
        assert_eq!(
            learner.get(0, 69).unwrap().board.to_fen(),
            all[69].board.to_fen()
        );
        let own = tmpdir("ingest-learner");
        assert_eq!(learner.save(&own, 0, u64::MAX).unwrap(), 70);
        assert!(learner.ingest(&own.join("yomon-nom.txt")).is_err());
        let _ = fs::remove_dir_all(&actor_dir);
        let _ = fs::remove_dir_all(&own);
    }

    #[test]
    fn loading_a_second_folder_never_rewinds_chunk_numbers() {
        let all = only(&samples(3, 9));
        let own = tmpdir("seq-own");
        let mut r = Replay::new([1000; SOURCES]);
        for k in 0..3 {
            r.push(0, &all[k * 10..k * 10 + 10]).unwrap();
            r.save(&own, 0, u64::MAX).unwrap();
        }
        let lessons = tmpdir("seq-lessons");
        let mut t = Replay::new([1000; SOURCES]);
        t.push(0, &all[30..40]).unwrap();
        t.save(&lessons, 0, u64::MAX).unwrap();
        let mut back = Replay::new([1000; SOURCES]);
        back.load(&own, 0, 1).unwrap();
        back.load(&lessons, 0, 1).unwrap();
        back.push(0, &all[40..45]).unwrap();
        back.save(&own, 0, u64::MAX).unwrap();
        assert_eq!(files(&own).len(), 4, "o'z bo'lagi ustidan yozildi");
        let _ = fs::remove_dir_all(&own);
        let _ = fs::remove_dir_all(&lessons);
    }

    #[test]
    fn batch_is_seeded_balanced_and_honest() {
        let all = only(&samples(4, 11));
        let mut r = Replay::new([1000; SOURCES]);
        r.push(0, &all[..200]).unwrap();
        r.push(3, &all[200..260]).unwrap();
        let a = r.batch([48, 0, 0, 16, 0], 7, 0.0, 0.0).unwrap();
        let b = r.batch([48, 0, 0, 16, 0], 7, 0.0, 0.0).unwrap();
        assert!(
            a.x == b.x && a.pi == b.pi && a.z == b.z,
            "bir xil seed boshqa partiya berdi"
        );
        assert_ne!(a.x, r.batch([48, 0, 0, 16, 0], 8, 0.0, 0.0).unwrap().x);
        assert_eq!(a.source.iter().filter(|&&s| s == 3).count(), 16);
        for i in 0..64 {
            let row = i * ACTION_SIZE..(i + 1) * ACTION_SIZE;
            let (pi, legal) = (&a.pi[row.clone()], &a.legal[row]);
            assert!((pi.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            assert!(pi.iter().zip(legal).all(|(&p, &l)| p == 0.0 || l == 1));
        }
        assert!(
            r.batch([1, 1, 0, 0, 0], 0, 0.0, 0.0).is_err(),
            "bo'sh manbadan namuna olindi"
        );
        let mut hits = vec![0u32; 200];
        let keys: Vec<f32> = (0..200).map(|i| r.get(0, i).unwrap().q).collect();
        for seed in 0..100 {
            for q in r.batch([200, 0, 0, 0, 0], seed, 0.0, 0.0).unwrap().q {
                hits[keys.iter().position(|&k| k == q).unwrap()] += 1;
            }
        }
        assert!(hits.iter().all(|&h| (50..160).contains(&h)), "{hits:?}");
    }

    #[test]
    fn hidden_history_keeps_repeated_positions_whole() {
        let all = only(&samples(12, 1));
        let hist = |x: &[f32]| -> f32 {
            (0..64)
                .map(|sq| x[sq * 109 + 13..(sq + 1) * 109].iter().sum::<f32>())
                .sum()
        };
        let mut seen = [0; 2];
        for s in all.iter().filter(|s| s.history.len() == 8) {
            if seen[s.rep2 as usize] >= 20 {
                continue;
            }
            seen[s.rep2 as usize] += 1;
            let mut r = Replay::new([1; SOURCES]);
            r.push(0, std::slice::from_ref(s)).unwrap();
            let b = r.batch([1, 0, 0, 0, 0], 3, 0.0, 1.0).unwrap();
            assert_eq!(hist(&b.x) == 0.0, !s.rep2);
        }
        assert!(seen[0] > 0 && seen[1] > 0, "{seen:?}");
    }

    #[test]
    fn disk_round_trip_appends_and_survives_damage() {
        let dir = tmpdir("disk");
        let all = only(&samples(4, 21));
        let mut r = Replay::new([1000; SOURCES]);
        r.push(0, &all[..100]).unwrap();
        r.push(3, &all[100..130]).unwrap();
        assert_eq!(r.save(&dir, 0, u64::MAX).unwrap(), 130);
        assert_eq!(
            r.save(&dir, 0, u64::MAX).unwrap(),
            0,
            "yangi yozuv yo'q, lekin yozildi"
        );
        let before = files(&dir);
        r.push(0, &all[130..200]).unwrap();
        r.save(&dir, 0, u64::MAX).unwrap();
        assert_eq!(files(&dir).len(), 3);
        assert!(before.iter().all(|f| files(&dir).contains(f)));
        let mut back = Replay::new([1000; SOURCES]);
        let rep = back.load(&dir, 0, 1).unwrap();
        assert_eq!(rep.loaded, [170, 0, 0, 30, 0]);
        for s in [0, 3] {
            assert_eq!(back.rings[s], r.rings[s]);
        }
        fs::write(dir.join("0000000009-r0-selfplay.tmp"), b"uzilgan").unwrap();
        assert_eq!(
            Replay::new([9; SOURCES])
                .load(&dir, 0, 1)
                .unwrap()
                .corrupt
                .len(),
            0
        );
        assert_eq!(files(&dir).len(), 3, "uzilgan yozuv qoldig'i tozalanmadi");
        back.push(0, &all[..5]).unwrap();
        back.save(&dir, 0, u64::MAX).unwrap();
        assert_eq!(files(&dir).len(), 4);
        let mut small = Replay::new([40; SOURCES]);
        assert_eq!(small.load(&dir, 0, 1).unwrap().loaded[0], 40);
        assert_eq!(
            small.get(0, 39).unwrap().board.to_fen(),
            all[4].board.to_fen()
        );
        assert_eq!(files(&dir).len(), 4);
        let victim = dir.join(&before[0]);
        let mut data = fs::read(&victim).unwrap();
        let mid = data.len() / 2;
        data[mid] ^= 1;
        fs::write(&victim, data).unwrap();
        let cut = dir.join(files(&dir).last().unwrap());
        let data = fs::read(&cut).unwrap();
        fs::write(&cut, &data[..data.len() - 3]).unwrap();
        let mut left = Replay::new([1000; SOURCES]);
        let rep = left.load(&dir, 0, 1).unwrap();
        assert_eq!(rep.corrupt.len(), 2);
        assert_eq!(rep.loaded, [70, 0, 0, 30, 0]);
        assert_eq!(
            files(&dir).iter().filter(|f| f.ends_with(".buzuq")).count(),
            2
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn other_versions_are_left_alone() {
        let dir = tmpdir("version");
        let all = only(&samples(1, 2));
        let mut r = Replay::new([1000; SOURCES]);
        r.push(0, &all[..10]).unwrap();
        r.save(&dir, 0, u64::MAX).unwrap();
        let name = files(&dir)[0].clone();
        let mut data = fs::read(dir.join(&name)).unwrap();
        data[8] += 1;
        fs::write(dir.join(&name), &data).unwrap();
        let mut back = Replay::new([1000; SOURCES]);
        let rep = back.load(&dir, 0, 1).unwrap();
        assert_eq!(
            (rep.foreign.len(), rep.corrupt.len(), rep.loaded[0]),
            (1, 0, 0)
        );
        back.push(0, &all[..3]).unwrap();
        back.save(&dir, 0, 0).unwrap();
        assert_eq!(
            fs::read(dir.join(&name)).unwrap(),
            data,
            "boshqa versiyadagi fayl o'zgardi"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn disk_limit_drops_old_selfplay_but_never_the_stockfish_lessons() {
        let dir = tmpdir("limit");
        let all = only(&samples(2, 31));
        let mut r = Replay::new([1000; SOURCES]);
        r.push(2, &all[..20]).unwrap();
        r.save(&dir, 0, u64::MAX).unwrap();
        let one = fs::metadata(dir.join(&files(&dir)[0])).unwrap().len();
        for part in all[20..120].chunks(20) {
            r.push(0, part).unwrap();
            r.save(&dir, 0, one * 4).unwrap();
        }
        let names = files(&dir);
        assert!(names[0].contains("stockfish"), "{names:?}");
        assert!((2..=5).contains(&names.len()), "{names:?}");
        assert!(names.last().unwrap().starts_with("0000000006"), "{names:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn teacher_lessons_are_never_written_or_read_back() {
        let dir = tmpdir("teacher");
        let all = only(&samples(2, 33));
        let mut r = Replay::new([1000; SOURCES]);
        r.push(1, &all[..20]).unwrap();
        assert_eq!(r.save(&dir, 0, u64::MAX).unwrap(), 0);
        assert!(files(&dir).is_empty(), "{:?}", files(&dir));
        let data = chunk_bytes(1, r.rings[1].iter());
        write_atomic(&dir.join(chunk_name(1, 0, 1)), &data).unwrap();
        let mut back = Replay::new([1000; SOURCES]);
        assert_eq!(back.load(&dir, 0, 1).unwrap().loaded[1], 0);
        assert_eq!(back.len(1), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn chunks_are_shared_between_any_number_of_processes() {
        let dir = tmpdir("world");
        let all = only(&samples(3, 41));
        for rank in 0..2 {
            let mut r = Replay::new([1000; SOURCES]);
            for part in all[rank * 60..(rank + 1) * 60].chunks(20) {
                r.push(0, part).unwrap();
                r.save(&dir, rank, u64::MAX).unwrap();
            }
        }
        assert_eq!(files(&dir).len(), 6);
        for world in [1, 2, 3] {
            let mut fens = Vec::new();
            for rank in 0..world {
                let mut r = Replay::new([1000; SOURCES]);
                r.load(&dir, rank, world).unwrap();
                fens.extend((0..r.len(0)).map(|i| r.get(0, i).unwrap().board.to_fen()));
            }
            let mut want: Vec<String> = all[..120].iter().map(|s| s.board.to_fen()).collect();
            fens.sort();
            want.sort();
            assert_eq!(fens, want, "{world} jarayon");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn damaged_bytes_never_panic() {
        for (k, (_, s)) in samples(1, 51).iter().enumerate().take(60) {
            let good = s.pack();
            for cut in 0..good.len() {
                assert!(Sample::unpack(&good[..cut]).is_none());
            }
            for i in 0..good.len() {
                let mut b = good.clone();
                b[i] = mix(k as u64, i as u64) as u8;
                let _ = Sample::unpack(&b);
            }
        }
    }
}
