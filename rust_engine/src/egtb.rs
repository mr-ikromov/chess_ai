use crate::game::Outcome;
use crate::replay::Sample;
use std::collections::HashMap;
use crate::play::{Game, HISTORY_LEN};
use crate::board::{Board, CastlingRights};
use crate::types::{Color, Piece, PieceType, Square};

pub type MaterialKey = Vec<(u8, u8)>;

const ILLEGAL: i8 = -128;
const UNKNOWN: i8 = -127;

const KING_CANON_10: [u8; 10] = [0, 1, 2, 3, 9, 10, 11, 18, 19, 27];

#[inline]
fn flip_diag(sq: u8) -> u8 {
    let f = sq & 7;
    let r = sq >> 3;
    f * 8 + r
}

#[derive(Clone, Copy)]
enum Sym {
    Id,
    FlipH,
    FlipV,
    FlipHV,
    FlipD,
    FlipDH,
    FlipDV,
    FlipDHV,
}

impl Sym {
    fn apply(self, sq: u8) -> u8 {
        match self {
            Sym::Id => sq,
            Sym::FlipH => sq ^ 7,
            Sym::FlipV => sq ^ 56,
            Sym::FlipHV => sq ^ 63,
            Sym::FlipD => flip_diag(sq),
            Sym::FlipDH => flip_diag(sq) ^ 7,
            Sym::FlipDV => flip_diag(sq) ^ 56,
            Sym::FlipDHV => flip_diag(sq) ^ 63,
        }
    }
    const ALL8: [Sym; 8] = [
        Sym::Id,
        Sym::FlipH,
        Sym::FlipV,
        Sym::FlipHV,
        Sym::FlipD,
        Sym::FlipDH,
        Sym::FlipDV,
        Sym::FlipDHV,
    ];
    const PAWN2: [Sym; 2] = [Sym::Id, Sym::FlipH];
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x1000_0000_01b3;

fn fnv_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

struct HashWriter<W: std::io::Write> {
    inner: W,
    hash: u64,
}

impl<W: std::io::Write> std::io::Write for HashWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        fnv_update(&mut self.hash, &buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

struct HashReader<R: std::io::Read> {
    inner: R,
    hash: u64,
}

impl<R: std::io::Read> std::io::Read for HashReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        fnv_update(&mut self.hash, &buf[..n]);
        Ok(n)
    }
}

pub struct Table {
    pub pieces: Vec<(Color, PieceType)>,
    has_pawn: bool,
    both_pawns: bool,
    wdl: Vec<i8>,
    dtm: Vec<u16>,
    n: usize,
}

pub struct Tablebase {
    tables: HashMap<MaterialKey, Table>,
    pub max_pieces: usize,
}

fn material_key(pieces: &[(Color, PieceType)]) -> MaterialKey {
    let mut k: MaterialKey = pieces.iter().map(|&(c, p)| (c as u8, p as u8)).collect();
    k.sort();
    k
}

fn collect_pieces(board: &Board) -> Vec<(Color, PieceType, Square)> {
    let mut out = Vec::new();
    for sq in Square::ALL {
        if let Some(p) = board.piece_at(sq) {
            out.push((p.color, p.piece_type, sq));
        }
    }
    out
}

impl Tablebase {
    pub fn new(max_pieces: usize) -> Tablebase {
        Tablebase {
            tables: HashMap::new(),
            max_pieces,
        }
    }

    pub fn num_tables(&self) -> usize {
        self.tables.len()
    }

    #[cfg(test)]
    pub fn has(&self, pieces: &[(Color, PieceType)]) -> bool {
        self.tables.contains_key(&material_key(pieces))
    }

    pub fn probe(&self, board: &Board) -> Option<(i8, u16)> {
        if board.all.count() as usize > self.max_pieces {
            return None;
        }
        if board.castling.0 != crate::board::CastlingRights::NONE.0 {
            return None;
        }
        let pieces = collect_pieces(board);
        let key = material_key(&pieces.iter().map(|&(c, p, _)| (c, p)).collect::<Vec<_>>());
        let table = self.tables.get(&key)?;
        let idx = table.index_of(board)?;
        let w = table.wdl[idx];
        if w == ILLEGAL || w == UNKNOWN {
            return None;
        }
        let dtm = table.dtm[idx];
        if w != 0 && (board.halfmove_clock + dtm as u32) > 100 {
            return None;
        }
        Some((w, dtm))
    }

    fn probe_exact(&self, board: &Board) -> Option<(i8, u16)> {
        if board.all.count() as usize > self.max_pieces {
            return None;
        }
        if board.castling.0 != crate::board::CastlingRights::NONE.0 {
            return None;
        }
        let pieces = collect_pieces(board);
        let key = material_key(&pieces.iter().map(|&(c, p, _)| (c, p)).collect::<Vec<_>>());
        let table = self.tables.get(&key)?;
        let idx = table.index_of(board)?;
        let w = table.wdl[idx];
        if w == ILLEGAL || w == UNKNOWN {
            return None;
        }
        Some((w, table.dtm[idx]))
    }

    pub fn solve(&mut self, pieces: Vec<(Color, PieceType)>) {
        let n = pieces.len();
        assert!(n <= 5, "bu modul <=5 dona");
        let mut canon = pieces.clone();
        canon.sort_by_key(|&(c, p)| {
            let king_first = !(c == Color::White && p == PieceType::King);
            (king_first, c as u8, p as u8)
        });
        let key = material_key(&canon);
        if self.tables.contains_key(&key) {
            return;
        }
        let table = Table::generate(canon, self);
        self.tables.insert(key, table);
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let tmp = format!("{}.tmp", path);
        let mut raw = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        raw.write_all(b"EGT3\0\0")?;
        let mut f = HashWriter {
            inner: raw,
            hash: FNV_OFFSET,
        };
        f.write_all(&(self.tables.len() as u32).to_le_bytes())?;
        f.write_all(&(self.max_pieces as u32).to_le_bytes())?;
        for table in self.tables.values() {
            f.write_all(&(table.pieces.len() as u32).to_le_bytes())?;
            for &(c, p) in &table.pieces {
                f.write_all(&[c as u8, p as u8])?;
            }
            f.write_all(&[table.has_pawn as u8])?;
            f.write_all(&(table.wdl.len() as u32).to_le_bytes())?;
            let wdl_bytes: Vec<u8> = table.wdl.iter().map(|&x| x as u8).collect();
            f.write_all(&wdl_bytes)?;
            let mut dtm_bytes = Vec::with_capacity(table.dtm.len() * 2);
            for &d in &table.dtm {
                dtm_bytes.extend_from_slice(&d.to_le_bytes());
            }
            f.write_all(&dtm_bytes)?;
        }
        let checksum = f.hash;
        f.flush()?;
        let mut raw = f.inner;
        raw.write_all(&checksum.to_le_bytes())?;
        raw.flush()?;
        drop(raw);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &str) -> std::io::Result<Tablebase> {
        use std::io::Read;
        let mut raw = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 6];
        raw.read_exact(&mut magic)?;
        if &magic != b"EGT3\0\0" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "noto'g'ri yoki eskirgan tablebase formati: qaytadan generatsiya qiling",
            ));
        }
        let mut f = HashReader {
            inner: raw,
            hash: FNV_OFFSET,
        };
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4)?;
        let num = u32::from_le_bytes(b4) as usize;
        f.read_exact(&mut b4)?;
        let max_pieces = u32::from_le_bytes(b4) as usize;
        if !(2..=7).contains(&max_pieces) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("tablebase max_pieces noto'g'ri: {max_pieces}"),
            ));
        }
        if num > 4096 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("tablebase jadval soni haqiqatga to'g'ri kelmaydi: {num}"),
            ));
        }
        let mut tb = Tablebase::new(max_pieces);
        for _ in 0..num {
            f.read_exact(&mut b4)?;
            let np = u32::from_le_bytes(b4) as usize;
            let mut pieces = Vec::with_capacity(np);
            for _ in 0..np {
                let mut pp = [0u8; 2];
                f.read_exact(&mut pp)?;
                let color = if pp[0] == 0 {
                    Color::White
                } else {
                    Color::Black
                };
                let piece = match pp[1] {
                    0 => PieceType::Pawn,
                    1 => PieceType::Knight,
                    2 => PieceType::Bishop,
                    3 => PieceType::Rook,
                    4 => PieceType::Queen,
                    5 => PieceType::King,
                    other => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("tablebase faylida noto'g'ri dona kodi: {other}"),
                        ))
                    }
                };
                pieces.push((color, piece));
            }
            let mut hp = [0u8; 1];
            f.read_exact(&mut hp)?;
            let has_pawn = hp[0] != 0;
            f.read_exact(&mut b4)?;
            let len = u32::from_le_bytes(b4) as usize;
            let mut wdl_bytes = vec![0u8; len];
            f.read_exact(&mut wdl_bytes)?;
            let wdl: Vec<i8> = wdl_bytes.iter().map(|&x| x as i8).collect();
            let mut dtm_bytes = vec![0u8; len * 2];
            f.read_exact(&mut dtm_bytes)?;
            let dtm: Vec<u16> = dtm_bytes
                .chunks(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let n = pieces.len();
            let key = material_key(&pieces);
            let both_pawns = Table::both_pawns(&pieces);
            let table = Table {
                pieces,
                has_pawn,
                both_pawns,
                wdl,
                dtm,
                n,
            };
            if table.wdl.len() != table.size() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "tablebase fayli eskirgan formatda ({} != {}): qaytadan generatsiya qiling",
                        table.wdl.len(),
                        table.size()
                    ),
                ));
            }
            tb.tables.insert(key, table);
        }
        let computed = f.hash;
        let mut stored = [0u8; 8];
        f.inner.read_exact(&mut stored).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "tablebase faylida checksum yo'q (fayl to'liq emas)",
            )
        })?;
        if u64::from_le_bytes(stored) != computed {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "tablebase fayli buzilgan (checksum mos kelmadi): qaytadan generatsiya qiling",
            ));
        }
        Ok(tb)
    }
}

impl Table {
    fn has_pawn(pieces: &[(Color, PieceType)]) -> bool {
        pieces.iter().any(|&(_, p)| p == PieceType::Pawn)
    }

    fn both_pawns(pieces: &[(Color, PieceType)]) -> bool {
        [Color::White, Color::Black].iter().all(|&c| {
            pieces
                .iter()
                .any(|&(pc, p)| pc == c && p == PieceType::Pawn)
        })
    }

    fn ep_square_for(&self, board: &Board) -> Option<u8> {
        let them = board.turn.opposite();
        let their_pawn = board.piece_bb(them, PieceType::Pawn).lsb()?.0;
        let ep = if board.turn == Color::White {
            their_pawn.checked_add(8)?
        } else {
            their_pawn.checked_sub(8)?
        };
        if ep >= 64 {
            return None;
        }
        if !board.has_legal_ep(Square(ep), board.turn, Square(their_pawn)) {
            return None;
        }
        Some(ep)
    }

    fn king_slots(&self) -> usize {
        if self.has_pawn {
            32
        } else {
            10
        }
    }

    fn size(&self) -> usize {
        let ks = self.king_slots();
        let ep_states = if self.both_pawns { 2 } else { 1 };
        ks * (1usize << (6 * (self.n - 1))) * 2 * ep_states
    }

    fn king_canon_index(has_pawn: bool, wk: u8) -> Option<usize> {
        if has_pawn {
            let f = wk & 7;
            if f > 3 {
                return None;
            }
            let r = wk >> 3;
            Some((r as usize) * 4 + f as usize)
        } else {
            KING_CANON_10.iter().position(|&s| s == wk)
        }
    }

    fn index_of(&self, board: &Board) -> Option<usize> {
        let pieces_on = collect_pieces(board);
        let wk = pieces_on
            .iter()
            .find(|&&(c, p, _)| c == Color::White && p == PieceType::King)?
            .2
             .0;
        let syms: &[Sym] = if self.has_pawn {
            &Sym::PAWN2
        } else {
            &Sym::ALL8
        };
        let stm = if board.turn == Color::White { 0 } else { 1 };
        let ep_bit = match board.ep_square {
            None => 0usize,
            Some(_) => {
                if !self.both_pawns {
                    return None;
                }
                if self.ep_square_for(board).map(Square) != board.ep_square {
                    return None;
                }
                1usize
            }
        };
        let mut best: Option<usize> = None;
        for &sym in syms {
            let wk2 = sym.apply(wk);
            let kc = match Self::king_canon_index(self.has_pawn, wk2) {
                Some(k) => k,
                None => continue,
            };
            let mut squares = vec![0u8; self.n];
            let mut used = [false; 64];
            squares[0] = wk2;
            used[wk2 as usize] = true;
            let mut ok = true;
            for (slot, &(c, p)) in self.pieces.iter().enumerate() {
                if slot == 0 {
                    continue;
                }
                let mut bsq: Option<u8> = None;
                for &(pc, pp, sq) in &pieces_on {
                    if pc == c && pp == p {
                        let s = sym.apply(sq.0);
                        if !used[s as usize] && (bsq.is_none() || s < bsq.unwrap()) {
                            bsq = Some(s);
                        }
                    }
                }
                match bsq {
                    Some(s) => {
                        used[s as usize] = true;
                        squares[slot] = s;
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut idx = kc;
            for &sq in squares.iter().take(self.n).skip(1) {
                idx = idx * 64 + sq as usize;
            }
            let mut full = idx * 2 + stm;
            if self.both_pawns {
                full = full * 2 + ep_bit;
            }
            best = Some(best.map_or(full, |b| b.min(full)));
        }
        best
    }

    fn board_of(&self, idx: usize) -> Option<Board> {
        let (ep_bit, idx) = if self.both_pawns {
            (idx & 1, idx >> 1)
        } else {
            (0, idx)
        };
        let stm = idx & 1;
        let mut rest = idx >> 1;
        let n = self.n;
        let mut squares = vec![0u8; n];
        for slot in (1..n).rev() {
            squares[slot] = (rest & 63) as u8;
            rest >>= 6;
        }
        let king_canon = rest;
        let wk = if self.has_pawn {
            if king_canon >= 32 {
                return None;
            }
            let r = king_canon / 4;
            let cf = king_canon % 4;
            (r * 8 + cf) as u8
        } else {
            if king_canon >= 10 {
                return None;
            }
            KING_CANON_10[king_canon]
        };
        squares[0] = wk;
        let mut seen = [false; 64];
        for &s in &squares {
            if seen[s as usize] {
                return None;
            }
            seen[s as usize] = true;
        }
        let mut board = Board::empty();
        for (slot, &(c, p)) in self.pieces.iter().enumerate() {
            let sq = Square(squares[slot]);
            if p == PieceType::Pawn {
                let r = sq.0 >> 3;
                if r == 0 || r == 7 {
                    return None;
                }
            }
            board.put_piece(sq, Piece::new(c, p));
        }
        board.turn = if stm == 0 { Color::White } else { Color::Black };
        board.castling = crate::board::CastlingRights::NONE;
        board.ep_square = None;
        let them = board.turn.opposite();
        let tk = board.pieces[them.index()][PieceType::King.index()].lsb()?;
        if board.is_attacked_by(tk, board.turn) {
            return None;
        }
        if board.pieces[Color::White.index()][PieceType::King.index()].is_empty()
            || board.pieces[Color::Black.index()][PieceType::King.index()].is_empty()
        {
            return None;
        }
        if ep_bit == 1 {
            let ep = self.ep_square_for(&board)?;
            board.ep_square = Some(Square(ep));
            board.recompute_zobrist();
        }
        Some(board)
    }

    fn generate(pieces: Vec<(Color, PieceType)>, tb: &Tablebase) -> Table {
        let has_pawn = Self::has_pawn(&pieces);
        let both_pawns = Self::both_pawns(&pieces);
        let n = pieces.len();
        let mut table = Table {
            pieces,
            has_pawn,
            both_pawns,
            n,
            wdl: Vec::new(),
            dtm: Vec::new(),
        };
        let size = table.size();
        table.wdl = vec![ILLEGAL; size];
        table.dtm = vec![0; size];
        use rayon::prelude::*;
        let class: Vec<(usize, i8, u16, bool)> = (0..size)
            .into_par_iter()
            .filter_map(|idx| {
                let board = table.board_of(idx)?;
                if table.index_of(&board) != Some(idx) {
                    return None;
                }
                if board.is_insufficient_material() {
                    return Some((idx, 0i8, 0u16, false));
                }
                let moves = board.legal_moves();
                if moves.is_empty() {
                    if board.in_check() {
                        Some((idx, -1, 0, false))
                    } else {
                        Some((idx, 0, 0, false))
                    }
                } else {
                    Some((idx, UNKNOWN, 0, true))
                }
            })
            .collect();
        let mut unknown = Vec::new();
        for (idx, w, dd, is_unknown) in class {
            table.wdl[idx] = w;
            table.dtm[idx] = dd;
            if is_unknown {
                unknown.push(idx);
            }
        }
        unknown.sort_unstable();
        struct Kids {
            same: Vec<usize>,
            sub: Vec<Option<(i8, u16)>>,
        }
        let cur_key = material_key(&table.pieces);
        let kids: Vec<Kids> = unknown
            .par_iter()
            .map(|&idx| {
                let board = table.board_of(idx).unwrap();
                let mut same = Vec::new();
                let mut sub = Vec::new();
                for mv in board.legal_moves() {
                    let mut child = board.clone();
                    child.make_move(mv);
                    let cp = collect_pieces(&child);
                    let ck = material_key(&cp.iter().map(|&(c, p, _)| (c, p)).collect::<Vec<_>>());
                    if ck == cur_key {
                        if let Some(ci) = table.index_of(&child) {
                            same.push(ci);
                        }
                    } else {
                        sub.push(tb.probe_exact(&child));
                    }
                }
                Kids { same, sub }
            })
            .collect();
        let max_sub_dtm = kids
            .iter()
            .flat_map(|k| k.sub.iter())
            .filter_map(|&sv| sv.map(|(_, cd)| cd))
            .max()
            .unwrap_or(0);
        let mut d: u16 = 1;
        loop {
            let mut changed = false;
            for i in 0..unknown.len() {
                let idx = unknown[i];
                if table.wdl[idx] != UNKNOWN {
                    continue;
                }
                let k = &kids[i];
                let mut win_this_layer = false;
                let mut all_resolved = true;
                let mut all_opp_win = true;
                let mut max_loss = 0u16;
                for &sv in &k.sub {
                    match sv {
                        None => {
                            all_resolved = false;
                            all_opp_win = false;
                        }
                        Some((cw, cd)) => {
                            if cw == -1 {
                                if cd + 1 == d {
                                    win_this_layer = true;
                                }
                                all_opp_win = false;
                            } else if cw == 0 {
                                all_opp_win = false;
                            } else {
                                max_loss = max_loss.max(cd + 1);
                            }
                        }
                    }
                }
                for &ci in &k.same {
                    let cw = table.wdl[ci];
                    if cw == UNKNOWN || cw == ILLEGAL {
                        all_resolved = false;
                        all_opp_win = false;
                        continue;
                    }
                    let cd = table.dtm[ci];
                    if cw == -1 {
                        if cd + 1 == d {
                            win_this_layer = true;
                        }
                        all_opp_win = false;
                    } else if cw == 0 {
                        all_opp_win = false;
                    } else {
                        max_loss = max_loss.max(cd + 1);
                    }
                }
                if win_this_layer {
                    table.wdl[idx] = 1;
                    table.dtm[idx] = d;
                    changed = true;
                } else if all_resolved && all_opp_win && max_loss == d {
                    table.wdl[idx] = -1;
                    table.dtm[idx] = d;
                    changed = true;
                }
            }
            d += 1;
            if !changed && d > max_sub_dtm + 1 {
                break;
            }
            if d > 1200 {
                break;
            }
        }
        for &idx in &unknown {
            if table.wdl[idx] == UNKNOWN {
                table.wdl[idx] = 0;
            }
        }
        table
    }
}

struct SampleRng(u64);

impl SampleRng {
    fn new(seed: u64) -> SampleRng {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        SampleRng(if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

const SAMPLE_PIECES: [PieceType; 5] = [
    PieceType::Queen,
    PieceType::Rook,
    PieceType::Bishop,
    PieceType::Knight,
    PieceType::Pawn,
];

fn random_board(rng: &mut SampleRng, n_pieces: usize) -> Option<Board> {
    let mut used = [false; 64];
    let mut squares = Vec::with_capacity(n_pieces);
    while squares.len() < n_pieces {
        let s = rng.below(64);
        if !used[s] {
            used[s] = true;
            squares.push(s);
        }
    }
    let mut board = Board::empty();
    board.put_piece(
        Square::new(squares[0] as u8),
        Piece::new(Color::White, PieceType::King),
    );
    board.put_piece(
        Square::new(squares[1] as u8),
        Piece::new(Color::Black, PieceType::King),
    );
    for &sq in &squares[2..] {
        let mut pt = SAMPLE_PIECES[rng.below(SAMPLE_PIECES.len())];
        let rank = sq >> 3;
        if pt == PieceType::Pawn && (rank == 0 || rank == 7) {
            pt = PieceType::Queen;
        }
        let color = if rng.below(2) == 0 {
            Color::White
        } else {
            Color::Black
        };
        board.put_piece(Square::new(sq as u8), Piece::new(color, pt));
    }
    board.turn = if rng.below(2) == 0 {
        Color::White
    } else {
        Color::Black
    };
    board.castling = CastlingRights(0);
    board.ep_square = None;
    board.halfmove_clock = 0;
    board.fullmove_number = 30 + rng.below(90) as u32;
    board.recompute_zobrist();
    let them = board.turn.opposite();
    if board.is_attacked_by(board.king_square(them), board.turn) {
        return None;
    }
    Some(board)
}

impl Tablebase {
    pub fn teach(&self, game: &mut Game, mut pick: impl FnMut(usize) -> usize) -> Vec<Sample> {
        let mut lessons = Vec::new();
        while game.rule_winner().is_none() {
            let Some(o) = self
                .probe(&game.board)
                .and_then(|_| self.optimal_actions(&game.board))
            else {
                break;
            };
            let action = o.actions[pick(o.actions.len())];
            let instructive = o.wdl != 0 || o.actions.len() < game.legal_actions().len();
            if instructive || lessons.is_empty() {
                lessons.push(Self::lesson(game, o));
            }
            if game.apply(action).is_err() {
                break;
            }
        }
        lessons
    }

    fn lesson(game: &Game, o: Optimal) -> Sample {
        let p = 1.0 / o.actions.len() as f32;
        Sample {
            board: game.board.clone(),
            history: game.board_history.iter().map(|b| b.mailbox).collect(),
            rep2: game.is_twofold(),
            rep3: game.is_threefold(),
            policy: o.actions.into_iter().map(|a| (a, p)).collect(),
            z: match o.wdl {
                1 => 0,
                -1 => 2,
                _ => 1,
            },
            q: o.wdl as f32,
            plies_left: o.dtm as u32,
        }
    }

    pub fn sample_records(&self, n: usize, max_pieces: usize, seed: u64) -> Vec<Sample> {
        use rayon::prelude::*;
        if n == 0 {
            return Vec::new();
        }
        let lo = 3usize;
        let hi = max_pieces.max(lo);
        let attempts = n.saturating_mul(24);
        let out: Vec<Sample> = (0..attempts)
            .into_par_iter()
            .filter_map(|i| {
                let mut rng = SampleRng::new(seed ^ (i as u64).wrapping_mul(0x9E37_79B9));
                let k = lo + rng.below(hi - lo + 1);
                let board = random_board(&mut rng, k)?;
                let mut game = Game::from_board(board);
                let skip = rng.below(HISTORY_LEN + 1);
                self.record_after(&mut game, skip, &mut rng)
            })
            .take_any(n)
            .collect();
        out
    }

    pub fn optimal_actions(&self, board: &Board) -> Option<Optimal> {
        let (wdl, dtm) = self.probe_exact(board)?;
        let game = Game::from_board(board.clone());
        let mut scored: Vec<(u32, i8, u16)> = Vec::new();
        for a in game.legal_actions() {
            let mut child = game.clone();
            child.apply(a).ok()?;
            let (cw, cd) = match child.board.outcome() {
                Outcome::Ongoing => self.probe_exact(&child.board)?,
                Outcome::Draw if !child.board.is_fifty_move_rule() => (0, 0),
                Outcome::Draw => self.probe_exact(&child.board).unwrap_or((0, 0)),
                _ => (-1, 0),
            };
            scored.push((a, -cw, cd));
        }
        let best_wdl = scored.iter().map(|s| s.1).max()?;
        let cands = scored.iter().filter(|s| s.1 == best_wdl);
        let best_dtm = if best_wdl > 0 {
            cands.clone().map(|s| s.2).min()?
        } else {
            cands.clone().map(|s| s.2).max()?
        };
        let actions = cands.filter(|s| s.2 == best_dtm).map(|s| s.0).collect();
        Some(Optimal { wdl, dtm, actions })
    }

    fn record_after(&self, game: &mut Game, plies: usize, rng: &mut SampleRng) -> Option<Sample> {
        for left in (0..=plies).rev() {
            if game.rule_winner().is_some() {
                return None;
            }
            self.probe(&game.board)?;
            let o = self.optimal_actions(&game.board)?;
            if left == 0 {
                return Some(Self::lesson(game, o));
            }
            game.apply(o.actions[rng.below(o.actions.len())]).ok()?;
        }
        None
    }

    pub fn sample_wins(
        &self,
        white: &[PieceType],
        black: &[PieceType],
        n: usize,
        seed: u64,
    ) -> Vec<String> {
        let mut rng = SampleRng::new(seed);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n.saturating_mul(2000) {
            if out.len() >= n {
                break;
            }
            let mut pieces = vec![
                Piece::new(Color::White, PieceType::King),
                Piece::new(Color::Black, PieceType::King),
            ];
            pieces.extend(white.iter().map(|&p| Piece::new(Color::White, p)));
            pieces.extend(black.iter().map(|&p| Piece::new(Color::Black, p)));
            let mut board = Board::empty();
            let mut ok = true;
            for p in pieces {
                let sq = Square::new(rng.below(64) as u8);
                let rank = sq.0 >> 3;
                if board.piece_at(sq).is_some()
                    || (p.piece_type == PieceType::Pawn && (rank == 0 || rank == 7))
                {
                    ok = false;
                    break;
                }
                board.put_piece(sq, p);
            }
            if !ok {
                continue;
            }
            board.turn = Color::White;
            board.castling = CastlingRights(0);
            board.fullmove_number = 60;
            board.recompute_zobrist();
            if board.is_attacked_by(board.king_square(Color::Black), Color::White) {
                continue;
            }
            if matches!(self.probe(&board), Some((1, _))) {
                out.push(board.to_fen());
            }
        }
        out
    }
}

pub struct Optimal {
    pub wdl: i8,
    pub dtm: u16,
    pub actions: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_fen(tb: &Tablebase, fen: &str) -> Option<(i8, u16)> {
        tb.probe(&Board::from_fen(fen).unwrap())
    }

    fn pc(c: Color, p: PieceType) -> (Color, PieceType) {
        (c, p)
    }

    #[test]
    fn sym_kqvk_win() {
        let mut tb = Tablebase::new(5);
        tb.solve(vec![
            pc(Color::White, PieceType::King),
            pc(Color::Black, PieceType::King),
        ]);
        tb.solve(vec![
            pc(Color::White, PieceType::King),
            pc(Color::White, PieceType::Queen),
            pc(Color::Black, PieceType::King),
        ]);
        let r = probe_fen(&tb, "8/8/8/4k3/8/4K3/8/4Q3 w - - 0 1").unwrap();
        assert_eq!(r.0, 1, "KQvK simmetriya bilan ham yutuq");
    }

    #[test]
    fn pawn_endgame_uses_half_board_king_index() {
        use crate::types::{Color::*, PieceType::*};
        let mut tb = Tablebase::new(5);
        tb.solve(vec![(White, King), (Black, King)]);
        for promo in [Queen, Rook, Bishop, Knight] {
            tb.solve(vec![(White, King), (White, promo), (Black, King)]);
        }
        tb.solve(vec![(White, King), (White, Pawn), (Black, King)]);
        assert!(tb.num_tables() >= 6);
        assert!(tb.has(&[(White, King), (White, Pawn), (Black, King)]));
        assert!(tb.has(&[(White, King), (White, Queen), (Black, King)]));
        assert!(!tb.has(&[(Black, King), (Black, Pawn), (White, King)]));
        let won = Board::from_fen("8/4P3/8/8/8/3k4/8/4K3 w - - 0 1").unwrap();
        let (wdl, dtm) = tb.probe(&won).expect("piyodali pozitsiya probe qilinmadi");
        assert_eq!(wdl, 1, "ilgarilagan piyoda yutuq bermadi");
        assert!(dtm > 0 && dtm < 60, "mantiqsiz DTM: {}", dtm);
        let drawn = Board::from_fen("8/8/8/3k4/8/8/4P3/4K3 w - - 0 1").unwrap();
        assert_eq!(
            tb.probe(&drawn).map(|(w, _)| w),
            Some(0),
            "durang aniqlanmadi"
        );
        let mirrored = Board::from_fen("8/3P4/8/8/8/4k3/8/3K4 w - - 0 1").unwrap();
        assert_eq!(
            tb.probe(&mirrored).map(|(w, _)| w),
            Some(1),
            "gorizontal ko'zguda natija o'zgardi"
        );
    }

    #[test]
    fn probe_guards_reject_unsupported_positions() {
        use crate::types::{Color::*, PieceType::*};
        let mut tb = Tablebase::new(3);
        tb.solve(vec![(White, King), (Black, King)]);
        tb.solve(vec![(White, King), (White, Rook), (Black, King)]);
        let many =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        assert!(
            tb.probe(&many).is_none(),
            "ko'p donali pozitsiya rad etilmadi"
        );
        let castling = Board::from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
        assert!(
            tb.probe(&castling).is_none(),
            "rokirovkali pozitsiya rad etilmadi"
        );
        let missing = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        assert!(
            tb.probe(&missing).is_none(),
            "jadvalsiz material rad etilmadi"
        );
    }

    #[test]
    fn save_and_load_preserves_every_probe() {
        use crate::types::{Color::*, PieceType::*};
        let mut tb = Tablebase::new(5);
        tb.solve(vec![(White, King), (Black, King)]);
        tb.solve(vec![(White, King), (White, Rook), (Black, King)]);
        let dir = std::env::temp_dir().join(format!("egtb_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tb.bin");
        let path_str = path.to_str().unwrap();
        tb.save(path_str).unwrap();
        let loaded = Tablebase::load(path_str).unwrap();
        assert_eq!(loaded.num_tables(), tb.num_tables());
        assert_eq!(loaded.max_pieces, tb.max_pieces);
        let fens = [
            "8/8/8/4k3/8/8/8/R3K3 w - - 0 1",
            "8/8/8/4k3/8/8/8/R3K3 b - - 0 1",
            "8/8/8/4k3/8/4K3/8/R7 w - - 3 2",
            "8/8/8/8/8/4k3/8/R3K3 b - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ];
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(tb.probe(&b), loaded.probe(&b), "probe farq qildi: {}", fen);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pawn_table_index_is_not_mirror_aliased() {
        let mut tb = Tablebase::new(5);
        tb.solve(vec![
            (Color::White, PieceType::King),
            (Color::Black, PieceType::King),
        ]);
        for piece in [
            PieceType::Queen,
            PieceType::Rook,
            PieceType::Bishop,
            PieceType::Knight,
            PieceType::Pawn,
        ] {
            tb.solve(vec![
                (Color::White, PieceType::King),
                (Color::White, piece),
                (Color::Black, PieceType::King),
            ]);
        }
        let draw = Board::from_fen("8/8/8/8/3Pk1K1/8/8/8 w - - 0 1").unwrap();
        let win = Board::from_fen("8/8/8/8/1K1Pk3/8/8/8 w - - 0 1").unwrap();
        let dv = tb.probe(&draw);
        let wv = tb.probe(&win);
        assert_ne!(
            dv, wv,
            "ko'zgu egizak bir xil slotni o'qiyapti: {dv:?} {wv:?}"
        );
        assert_eq!(
            dv.map(|(w, _)| w),
            Some(0),
            "oq d4 ni himoyalay olmaydi: durang"
        );
        assert_eq!(wv.map(|(w, _)| w), Some(1), "Kc4 d4 ni himoyalaydi: yutuq");
    }

    #[test]
    fn fifty_move_guard_counts_plies_once() {
        let mut tb = Tablebase::new(5);
        tb.solve(vec![
            (Color::White, PieceType::King),
            (Color::Black, PieceType::King),
        ]);
        tb.solve(vec![
            (Color::White, PieceType::King),
            (Color::White, PieceType::Rook),
            (Color::Black, PieceType::King),
        ]);
        let base = Board::from_fen("8/8/8/8/8/8/4k3/K6R w - - 0 1").unwrap();
        let (w, dtm) = tb
            .probe(&base)
            .expect("tayanch pozitsiya yutuq bo'lishi kerak");
        assert_eq!(w, 1);
        let hm = 100 - dtm as u32 - 2;
        let fen = format!("8/8/8/8/8/8/4k3/K6R w - - {hm} 1");
        let late = Board::from_fen(&fen).unwrap();
        assert_eq!(
            tb.probe(&late),
            Some((1, dtm)),
            "mat 50-yurish chegarasidan oldin keladi, qo'riqchi rad etmasligi kerak"
        );
    }

    #[test]
    fn en_passant_gets_its_own_index_slot() {
        let pieces = vec![
            (Color::White, PieceType::King),
            (Color::White, PieceType::Pawn),
            (Color::Black, PieceType::King),
            (Color::Black, PieceType::Pawn),
        ];
        assert!(Table::both_pawns(&pieces));
        let n = pieces.len();
        let mut t = Table {
            pieces,
            has_pawn: true,
            both_pawns: true,
            wdl: Vec::new(),
            dtm: Vec::new(),
            n,
        };
        let size = t.size();
        t.wdl = vec![0; size];
        t.dtm = vec![0; size];
        let with_ep = Board::from_fen("8/8/8/8/3pP3/8/8/K2k4 b - e3 0 1").unwrap();
        let no_ep = Board::from_fen("8/8/8/8/3pP3/8/8/K2k4 b - - 0 1").unwrap();
        assert!(with_ep.ep_square.is_some(), "ep maydoni saqlanmadi");
        assert!(no_ep.ep_square.is_none());
        let a = t.index_of(&with_ep).expect("ep pozitsiyasi indekslanmadi");
        let b = t.index_of(&no_ep).expect("ep'siz pozitsiya indekslanmadi");
        assert_ne!(a, b, "ep va ep'siz pozitsiya bitta slotni bo'lishdi");
        let back = t.board_of(a).expect("board_of ep slotini tiklamadi");
        assert_eq!(back.ep_square, with_ep.ep_square);
        assert_eq!(t.index_of(&back), Some(a), "ep slot aylanishi buzildi");
        let back0 = t.board_of(b).expect("board_of ep'siz slotini tiklamadi");
        assert_eq!(back0.ep_square, None);
        assert_eq!(t.index_of(&back0), Some(b), "ep'siz slot aylanishi buzildi");
    }

    #[test]
    fn single_pawn_tables_reject_ep_positions() {
        let pieces = vec![
            (Color::White, PieceType::King),
            (Color::White, PieceType::Pawn),
            (Color::Black, PieceType::King),
        ];
        assert!(!Table::both_pawns(&pieces));
        let n = pieces.len();
        let mut t = Table {
            pieces,
            has_pawn: true,
            both_pawns: false,
            wdl: Vec::new(),
            dtm: Vec::new(),
            n,
        };
        let size = t.size();
        t.wdl = vec![0; size];
        t.dtm = vec![0; size];
        let b = Board::from_fen("8/8/8/8/4P3/8/8/K2k4 b - e3 0 1").unwrap();
        if b.ep_square.is_some() {
            assert_eq!(t.index_of(&b), None, "ep jadvalsiz material qabul qildi");
        }
    }

    #[test]
    fn load_detects_corrupted_payload() {
        let mut tb = Tablebase::new(5);
        tb.solve(vec![
            (Color::White, PieceType::King),
            (Color::Black, PieceType::King),
        ]);
        tb.solve(vec![
            (Color::White, PieceType::King),
            (Color::White, PieceType::Rook),
            (Color::Black, PieceType::King),
        ]);
        let dir = std::env::temp_dir().join(format!("egtb_hash_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tb.bin");
        let ps = path.to_str().unwrap();
        tb.save(ps).unwrap();
        assert!(Tablebase::load(ps).is_ok(), "toza fayl rad etildi");
        let raw = std::fs::read(ps).unwrap();
        for off in [20usize, raw.len() / 2, raw.len() - 20] {
            let mut bad = raw.clone();
            bad[off] ^= 0xFF;
            let p2 = dir.join("bad.bin");
            std::fs::write(&p2, &bad).unwrap();
            assert!(
                Tablebase::load(p2.to_str().unwrap()).is_err(),
                "buzilgan bayt (offset {off}) aniqlanmadi"
            );
        }
        let mut no_sum = raw.clone();
        no_sum.truncate(raw.len() - 8);
        let p3 = dir.join("nosum.bin");
        std::fs::write(&p3, &no_sum).unwrap();
        assert!(
            Tablebase::load(p3.to_str().unwrap()).is_err(),
            "checksumsiz fayl qabul qilindi"
        );
        let mut bad_mp = raw.clone();
        bad_mp[10..14].copy_from_slice(&u32::MAX.to_le_bytes());
        let p4 = dir.join("mp.bin");
        std::fs::write(&p4, &bad_mp).unwrap();
        assert!(
            Tablebase::load(p4.to_str().unwrap()).is_err(),
            "max_pieces validatsiyasi ishlamadi"
        );
        let mut bad_piece = raw.clone();
        bad_piece[19] = 9;
        let hash = {
            let mut h = FNV_OFFSET;
            fnv_update(&mut h, &bad_piece[6..bad_piece.len() - 8]);
            h
        };
        let n = bad_piece.len();
        bad_piece[n - 8..].copy_from_slice(&hash.to_le_bytes());
        let p5 = dir.join("piece.bin");
        std::fs::write(&p5, &bad_piece).unwrap();
        match Tablebase::load(p5.to_str().unwrap()) {
            Ok(_) => panic!("noto'g'ri dona kodi qabul qilindi"),
            Err(e) => assert!(
                e.to_string().contains("dona kodi"),
                "boshqa xato qaytdi: {e}"
            ),
        }
        let wdl_len_off = 6 + 4 + 4 + 4 + 2 * 2 + 1;
        let declared = u32::from_le_bytes(raw[wdl_len_off..wdl_len_off + 4].try_into().unwrap());
        let mut bad_len = raw.clone();
        bad_len[wdl_len_off..wdl_len_off + 4].copy_from_slice(&(declared / 2).to_le_bytes());
        let p7 = dir.join("len.bin");
        std::fs::write(&p7, &bad_len).unwrap();
        match Tablebase::load(p7.to_str().unwrap()) {
            Ok(_) => panic!("noto'g'ri jadval hajmi qabul qilindi"),
            Err(e) => {
                let m = e.to_string();
                assert!(
                    m.contains("eskirgan formatda") || m.contains("buzilgan"),
                    "kutilmagan xato: {m}"
                );
            }
        }
        let mut bad_count = raw.clone();
        bad_count[6..10].copy_from_slice(&9999u32.to_le_bytes());
        let p6 = dir.join("count.bin");
        std::fs::write(&p6, &bad_count).unwrap();
        assert!(
            Tablebase::load(p6.to_str().unwrap()).is_err(),
            "jadval soni validatsiyasi ishlamadi"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_rejects_missing_and_corrupt_files() {
        assert!(Tablebase::load("/yoq/bunday/fayl.bin").is_err());
        let dir = std::env::temp_dir().join(format!("egtb_bad_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.bin");
        std::fs::write(&bad, b"SALOM\0\0\0\0").unwrap();
        assert!(
            Tablebase::load(bad.to_str().unwrap()).is_err(),
            "noto'g'ri sehr qabul qilindi"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sym_krvk_win() {
        let mut tb = Tablebase::new(5);
        tb.solve(vec![
            pc(Color::White, PieceType::King),
            pc(Color::Black, PieceType::King),
        ]);
        tb.solve(vec![
            pc(Color::White, PieceType::King),
            pc(Color::White, PieceType::Rook),
            pc(Color::Black, PieceType::King),
        ]);
        let r = probe_fen(&tb, "8/8/8/4k3/8/4K3/8/4R3 w - - 0 1").unwrap();
        assert_eq!(r.0, 1);
    }

    #[test]
    fn sym_knvk_draw() {
        let mut tb = Tablebase::new(5);
        tb.solve(vec![
            pc(Color::White, PieceType::King),
            pc(Color::Black, PieceType::King),
        ]);
        tb.solve(vec![
            pc(Color::White, PieceType::King),
            pc(Color::White, PieceType::Knight),
            pc(Color::Black, PieceType::King),
        ]);
        let r = probe_fen(&tb, "8/8/8/4k3/8/4K3/8/4N3 w - - 0 1").unwrap();
        assert_eq!(r.0, 0);
    }
}
