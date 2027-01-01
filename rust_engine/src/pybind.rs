use pyo3::prelude::*;
use crate::board::Board;
use crate::types::Color;
use crate::game::Outcome;
use crate::play::MAX_PLIES;
use crate::egtb::Tablebase as RustTablebase;
use crate::search::Searcher as RustSearcher;
use crate::forest::SelfPlayForest as RustForest;
use crate::encoding::{ACTION_SIZE, GLOBAL_FEATURES, INPUT_SIZE, SQ_FEATURES};

#[pyclass]
#[derive(Clone)]
struct GameState {
    board: Board,
    history: Vec<u64>,
    board_history: Vec<Board>,
    ply_count: u32,
}

#[pymethods]
impl GameState {
    #[new]
    fn new() -> Self {
        let board = Board::startpos();
        let h = board.zobrist_hash();
        GameState {
            board,
            history: vec![h],
            board_history: Vec::new(),
            ply_count: 0,
        }
    }

    #[staticmethod]
    fn from_fen(fen: &str) -> PyResult<GameState> {
        let board = Board::from_fen(fen).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let h = board.zobrist_hash();
        Ok(GameState {
            board,
            history: vec![h],
            board_history: Vec::new(),
            ply_count: 0,
        })
    }

    fn clone(&self) -> GameState {
        Clone::clone(self)
    }

    #[getter]
    fn player(&self) -> i8 {
        if self.board.turn == Color::White {
            1
        } else {
            -1
        }
    }

    #[getter]
    fn ply(&self) -> u32 {
        self.ply_count
    }

    fn legal_actions(&self) -> Vec<u32> {
        self.board.legal_actions()
    }

    fn is_threefold(&self) -> bool {
        let cur = *self.history.last().unwrap();
        self.history.iter().filter(|&&h| h == cur).count() >= 3
    }

    fn status(&self) -> (Option<i8>, Vec<u32>) {
        match self.board.outcome() {
            Outcome::WhiteWins => (Some(1), vec![]),
            Outcome::BlackWins => (Some(-1), vec![]),
            Outcome::Draw => (Some(0), vec![]),
            Outcome::Ongoing => {
                if self.is_threefold() || self.ply_count >= MAX_PLIES {
                    (Some(0), vec![])
                } else {
                    (None, self.board.legal_actions())
                }
            }
        }
    }

    fn winner(&self) -> Option<i8> {
        self.status().0
    }

    fn apply(&mut self, action: u32) -> PyResult<()> {
        let mv = self.board.action_to_move(action).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("action {} legal emas", action))
        })?;
        self.board_history.insert(0, self.board.clone());
        if self.board_history.len() > 8 {
            self.board_history.pop();
        }
        self.board.make_move(mv);
        self.ply_count += 1;
        self.history.push(self.board.zobrist_hash());
        Ok(())
    }

    fn encode(&self) -> Vec<f32> {
        self.board
            .encode_full_boards(&self.board_history, self.is_twofold(), self.is_threefold())
    }

    fn fen(&self) -> String {
        self.board.to_fen()
    }

    fn board_list(&self) -> Vec<i8> {
        let mut out = vec![0i8; 64];
        for sq in crate::types::Square::ALL {
            if let Some(p) = self.board.piece_at(sq) {
                let r = (p.piece_type.index() + 1) as i8;
                out[sq.index()] = if p.color == Color::White { r } else { -r };
            }
        }
        out
    }
}

impl GameState {
    fn is_twofold(&self) -> bool {
        let cur = *self.history.last().unwrap();
        self.history.iter().filter(|&&h| h == cur).count() >= 2
    }
}

#[pyfunction]
fn action_size() -> usize {
    ACTION_SIZE
}

#[pyfunction]
fn action_squares() -> Vec<Option<(u8, u8, u8)>> {
    crate::encoding::action_squares()
}

#[pyfunction]
fn input_size() -> usize {
    INPUT_SIZE
}

#[pyfunction]
fn sq_features() -> usize {
    SQ_FEATURES
}

#[pyfunction]
fn global_features() -> usize {
    GLOBAL_FEATURES
}

#[pyfunction]
fn max_plies() -> u32 {
    MAX_PLIES
}

#[pyclass]
struct Tablebase {
    inner: std::sync::Arc<RustTablebase>,
}

#[pymethods]
impl Tablebase {
    #[staticmethod]
    fn generate_3piece() -> Self {
        use crate::types::{Color::*, PieceType::*};
        let mut tb = RustTablebase::new(5);
        tb.solve(vec![(White, King), (Black, King)]);
        for piece in [Queen, Rook, Bishop, Knight, Pawn] {
            tb.solve(vec![(White, King), (White, piece), (Black, King)]);
            tb.solve(vec![(Black, King), (Black, piece), (White, King)]);
        }
        Tablebase { inner: tb.into() }
    }

    #[staticmethod]
    fn generate_4piece() -> Self {
        use crate::types::{Color::*, PieceType::*};
        let mut tb = RustTablebase::new(5);
        tb.solve(vec![(White, King), (Black, King)]);
        for piece in [Queen, Rook, Bishop, Knight, Pawn] {
            tb.solve(vec![(White, King), (White, piece), (Black, King)]);
            tb.solve(vec![(Black, King), (Black, piece), (White, King)]);
        }
        let strong = [Queen, Rook, Bishop, Knight, Pawn];
        for &wp in &strong {
            for &bp in &strong {
                tb.solve(vec![(White, King), (White, wp), (Black, King), (Black, bp)]);
            }
        }
        for &(a, b) in &[
            (Queen, Queen),
            (Queen, Rook),
            (Queen, Bishop),
            (Queen, Knight),
            (Rook, Rook),
            (Rook, Bishop),
            (Rook, Knight),
            (Bishop, Bishop),
            (Bishop, Knight),
            (Knight, Knight),
            (Queen, Pawn),
            (Rook, Pawn),
            (Bishop, Pawn),
            (Knight, Pawn),
            (Pawn, Pawn),
        ] {
            tb.solve(vec![(White, King), (White, a), (White, b), (Black, King)]);
            tb.solve(vec![(Black, King), (Black, a), (Black, b), (White, King)]);
        }
        Tablebase { inner: tb.into() }
    }

    fn save(&self, path: &str) -> PyResult<()> {
        self.inner
            .save(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn load(path: &str) -> PyResult<Tablebase> {
        let inner = RustTablebase::load(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(Tablebase {
            inner: inner.into(),
        })
    }

    fn num_tables(&self) -> usize {
        self.inner.num_tables()
    }

    fn optimal_fen(&self, fen: &str) -> Option<(i8, u16, Vec<u32>)> {
        let board = Board::from_fen(fen).ok()?;
        let o = self.inner.optimal_actions(&board)?;
        Some((o.wdl, o.dtm, o.actions))
    }

    fn sample_wins(&self, white: &str, black: &str, n: usize, seed: u64) -> PyResult<Vec<String>> {
        let parse = |s: &str| -> PyResult<Vec<crate::types::PieceType>> {
            use crate::types::PieceType::*;
            s.chars()
                .map(|c| match c {
                    'P' => Ok(Pawn),
                    'N' => Ok(Knight),
                    'B' => Ok(Bishop),
                    'R' => Ok(Rook),
                    'Q' => Ok(Queen),
                    _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "noma'lum dona: {c}"
                    ))),
                })
                .collect()
        };
        Ok(self
            .inner
            .sample_wins(&parse(white)?, &parse(black)?, n, seed))
    }

    fn probe_fen(&self, fen: &str) -> Option<(i8, u16)> {
        let board = Board::from_fen(fen).ok()?;
        self.inner.probe(&board)
    }
}

#[pyclass]
struct SelfPlayForest {
    inner: RustForest,
}

#[pymethods]
impl SelfPlayForest {
    #[new]
    #[pyo3(signature = (n_parallel, target_games, sims, c_puct=1.6,
                        dirichlet_alpha=0.3, dirichlet_eps=0.25, temp_moves=20,
                        opening_random_plies=8, leaves_per_wave=4, seed=0,
                        temp_linear=false, fpu=0.2, resign_threshold=-1.0,
                        resign_playthrough=0.1, fast_sims=0, full_prob=1.0,
                        forced_k=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_parallel: u32,
        target_games: u32,
        sims: u32,
        c_puct: f64,
        dirichlet_alpha: f64,
        dirichlet_eps: f64,
        temp_moves: u32,
        opening_random_plies: u32,
        leaves_per_wave: u32,
        seed: u64,
        temp_linear: bool,
        fpu: f64,
        resign_threshold: f64,
        resign_playthrough: f64,
        fast_sims: u32,
        full_prob: f64,
        forced_k: f64,
    ) -> Self {
        SelfPlayForest {
            inner: RustForest::new(
                n_parallel,
                target_games,
                sims,
                c_puct,
                dirichlet_alpha,
                dirichlet_eps,
                temp_moves,
                opening_random_plies,
                leaves_per_wave,
                seed,
                temp_linear,
                fpu,
                resign_threshold,
                resign_playthrough,
                fast_sims,
                full_prob,
                forced_k,
            ),
        }
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn set_sims(&mut self, sims: u32) {
        self.inner.set_sims(sims);
    }

    fn set_resign_threshold(&mut self, threshold: f64) {
        self.inner.set_resign_threshold(threshold);
    }

    #[getter]
    fn finished_games(&self) -> u32 {
        self.inner.finished_games()
    }

    fn set_openings(&mut self, openings: Vec<Vec<String>>) -> PyResult<()> {
        self.inner.set_openings(&openings).map_err(value_err)
    }

    fn set_start_fens(&mut self, fens: Vec<String>) -> PyResult<()> {
        self.inner.set_start_fens(&fens).map_err(value_err)
    }

    fn seed_fen(&mut self, fen: &str) -> bool {
        self.inner.seed_single_fen(fen)
    }

    fn collect<'py>(&mut self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f32>> {
        use numpy::IntoPyArray;
        let v = py.allow_threads(|| self.inner.collect());
        let m = v.len() / INPUT_SIZE;
        let arr = ndarray_from_vec(v, m, INPUT_SIZE);
        arr.into_pyarray_bound(py)
    }

    fn apply(
        &mut self,
        py: Python<'_>,
        logits: numpy::PyReadonlyArray2<f32>,
        values: numpy::PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        check_apply_shapes(
            "SelfPlayForest.apply",
            self.inner.pending_len(),
            &logits,
            &values,
        )?;
        let lg = logits.as_slice()?;
        let vl = values.as_slice()?;
        py.allow_threads(|| self.inner.apply(lg, vl));
        Ok(())
    }

    #[getter]
    fn white_wins(&self) -> u32 {
        self.inner.white_wins
    }

    #[getter]
    fn black_wins(&self) -> u32 {
        self.inner.black_wins
    }

    #[getter]
    fn draws(&self) -> u32 {
        self.inner.draws
    }

    #[getter]
    fn total_plies(&self) -> u64 {
        self.inner.total_plies
    }

    #[getter]
    fn tb_games(&self) -> u32 {
        self.inner.tb_games
    }

    #[getter]
    fn tb_lessons(&self) -> u64 {
        self.inner.tb_lessons
    }

    fn check_integrity(&self) -> (u64, u64) {
        self.inner.check_integrity()
    }

    #[getter]
    fn resigned_games(&self) -> u32 {
        self.inner.resigned_games
    }

    #[getter]
    fn resign_checked(&self) -> u32 {
        self.inner.resign_checked
    }

    #[getter]
    fn resign_false_positives(&self) -> u32 {
        self.inner.resign_false_positives
    }

    fn set_tablebase(&mut self, tb: &Tablebase) {
        self.inner.set_tablebase(tb.inner.clone());
    }

    fn set_temp_endgame(&mut self, tau: f64) {
        self.inner.set_temp_endgame(tau);
    }
}

type PyRecord = (Vec<String>, Vec<u32>, Vec<f32>, u8, f32, u32, bool, bool);

#[pyclass]
struct EvalStream {
    inner: crate::lichess::EvalStream,
    ready: Vec<crate::replay::Sample>,
}

#[pymethods]
impl EvalStream {
    #[new]
    fn new() -> PyResult<Self> {
        Ok(EvalStream {
            inner: crate::lichess::EvalStream::new()?,
            ready: Vec::new(),
        })
    }

    fn feed(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<usize> {
        let inner = &mut self.inner;
        let (samples, skipped) = py.allow_threads(|| inner.feed(data))?;
        self.ready.extend(samples);
        Ok(skipped)
    }

    fn __len__(&self) -> usize {
        self.ready.len()
    }

    fn drop(&mut self, n: usize) {
        self.ready.drain(..n.min(self.ready.len()));
    }
}

#[pyclass]
struct Lessons {
    ready: std::collections::VecDeque<crate::replay::Sample>,
    #[pyo3(get)]
    bad: usize,
}

#[pymethods]
impl Lessons {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        fen_offsets: numpy::PyReadonlyArray1<i32>,
        fens: numpy::PyReadonlyArray1<u8>,
        move_lists: numpy::PyReadonlyArray1<i32>,
        move_offsets: numpy::PyReadonlyArray1<i32>,
        moves: numpy::PyReadonlyArray1<u8>,
        prob_lists: numpy::PyReadonlyArray1<i32>,
        probs: numpy::PyReadonlyArray1<f32>,
        values: numpy::PyReadonlyArray1<f32>,
        wdl: numpy::PyReadonlyArray1<u8>,
        mates: numpy::PyReadonlyArray1<u16>,
    ) -> PyResult<Self> {
        let columns = crate::lessons::Columns {
            fen_offsets: fen_offsets.as_slice()?,
            fens: fens.as_slice()?,
            move_lists: move_lists.as_slice()?,
            move_offsets: move_offsets.as_slice()?,
            moves: moves.as_slice()?,
            prob_lists: prob_lists.as_slice()?,
            probs: probs.as_slice()?,
            values: values.as_slice()?,
            wdl: wdl.as_slice()?,
            mates: mates.as_slice()?,
        };
        let (samples, bad) = py.allow_threads(|| crate::lessons::lessons(&columns));
        Ok(Lessons {
            ready: samples.into(),
            bad,
        })
    }

    fn __len__(&self) -> usize {
        self.ready.len()
    }
}

#[pyfunction]
fn count_records(dir: &str) -> PyResult<std::collections::HashMap<&'static str, usize>> {
    let n = crate::replay::count_records(std::path::Path::new(dir))?;
    Ok(crate::replay::SOURCE_NAMES.into_iter().zip(n).collect())
}

#[pyclass]
struct Replay {
    inner: crate::replay::Replay,
}

impl Replay {
    fn source(name: &str) -> PyResult<usize> {
        crate::replay::SOURCE_NAMES
            .iter()
            .position(|&s| s == name)
            .ok_or_else(|| value_err(format!("noma'lum manba: {name}")))
    }
}

#[pymethods]
impl Replay {
    #[new]
    #[pyo3(signature = (selfplay, teacher=0, stockfish=0, tablebase=0, av=0))]
    fn new(selfplay: usize, teacher: usize, stockfish: usize, tablebase: usize, av: usize) -> Self {
        Replay {
            inner: crate::replay::Replay::new([selfplay, teacher, stockfish, tablebase, av]),
        }
    }

    #[pyo3(signature = (path, n=usize::MAX, skip=0))]
    fn push_chessbench(
        &mut self,
        py: Python<'_>,
        path: &str,
        n: usize,
        skip: usize,
    ) -> PyResult<(usize, usize)> {
        let inner = &mut self.inner;
        py.allow_threads(|| {
            let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            let mut got = 0;
            let bad = crate::chessbench::load_chunked(&data, skip, n, 1 << 20, |s| {
                got += s.len();
                inner.push(4, &s)
            })?;
            Ok((got, bad))
        })
        .map_err(value_err)
    }

    #[pyo3(signature = (source="selfplay"))]
    fn size(&self, source: &str) -> PyResult<usize> {
        Ok(self.inner.len(Self::source(source)?))
    }

    fn bytes(&self) -> usize {
        self.inner.bytes()
    }

    #[pyo3(signature = (source="selfplay"))]
    fn capacity(&self, source: &str) -> PyResult<usize> {
        Ok(self.inner.capacity(Self::source(source)?))
    }

    fn set_capacity(&mut self, source: &str, cap: usize) -> PyResult<()> {
        self.inner.set_capacity(Self::source(source)?, cap);
        Ok(())
    }

    fn push_selfplay(&mut self, py: Python<'_>, forest: &mut SelfPlayForest) -> PyResult<usize> {
        let inner = &mut self.inner;
        py.allow_threads(|| {
            let samples = forest.inner.take_samples();
            let lessons = forest.inner.take_lessons();
            inner.push(0, &samples)?;
            if inner.capacity(3) > 0 {
                inner.push(3, &lessons)?;
            }
            Ok(samples.len())
        })
        .map_err(value_err)
    }

    fn push_teacher(
        &mut self,
        py: Python<'_>,
        stream: &mut EvalStream,
        n: usize,
    ) -> PyResult<usize> {
        let batch: Vec<_> = stream.ready.drain(..n.min(stream.ready.len())).collect();
        let inner = &mut self.inner;
        py.allow_threads(|| inner.push(1, &batch))
            .map_err(value_err)?;
        Ok(batch.len())
    }

    fn push_lessons(&mut self, py: Python<'_>, lessons: &mut Lessons, n: usize) -> PyResult<usize> {
        let batch: Vec<_> = lessons.ready.drain(..n.min(lessons.ready.len())).collect();
        let inner = &mut self.inner;
        py.allow_threads(|| inner.push(1, &batch))
            .map_err(value_err)?;
        Ok(batch.len())
    }

    fn push_tablebase(
        &mut self,
        py: Python<'_>,
        tb: &Tablebase,
        n: usize,
        max_pieces: usize,
        seed: u64,
    ) -> PyResult<(usize, usize, usize)> {
        let inner = &mut self.inner;
        py.allow_threads(|| {
            let samples = tb.inner.sample_records(n, max_pieces, seed);
            let count = |z: u8| samples.iter().filter(|s| s.z == z).count();
            inner
                .push(3, &samples)
                .map(|_| (count(0), count(1), count(2)))
        })
        .map_err(value_err)
    }

    fn push(&mut self, source: &str, records: Vec<PyRecord>) -> PyResult<()> {
        let source = Self::source(source)?;
        let samples = records
            .into_iter()
            .map(|(fens, actions, pi, z, q, plies_left, rep2, rep3)| {
                if actions.len() != pi.len() {
                    return Err("yurishlar va ehtimollar soni teng emas".to_string());
                }
                let mut boards = fens
                    .iter()
                    .filter(|f| !f.is_empty())
                    .map(|f| Board::from_fen(f))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter();
                Ok(crate::replay::Sample {
                    board: boards.next().ok_or("FEN yo'q")?,
                    history: boards.map(|b| b.mailbox).collect(),
                    rep2,
                    rep3,
                    policy: actions.into_iter().zip(pi).collect(),
                    z,
                    q,
                    plies_left,
                })
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(value_err)?;
        self.inner.push(source, &samples).map_err(value_err)
    }

    #[allow(clippy::type_complexity)]
    fn get(
        &self,
        source: &str,
        i: usize,
    ) -> PyResult<(
        String,
        Vec<String>,
        Vec<(u32, f32)>,
        u8,
        f32,
        u32,
        bool,
        bool,
    )> {
        let s = self.inner.get(Self::source(source)?, i).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("{source}[{i}] yo'q"))
        })?;
        let placement = |m: &crate::encoding::Mailbox| {
            let mut b = Board::empty();
            for (sq, p) in m.iter().enumerate() {
                if let Some(p) = p {
                    b.put_piece(crate::types::Square::new(sq as u8), *p);
                }
            }
            b.to_fen().split(' ').next().unwrap_or_default().to_string()
        };
        let history = s.history.iter().map(placement).collect();
        Ok((
            s.board.to_fen(),
            history,
            s.policy,
            s.z,
            s.q,
            s.plies_left,
            s.rep2,
            s.rep3,
        ))
    }

    #[pyo3(signature = (seed, selfplay=0, teacher=0, stockfish=0, tablebase=0, av=0, mirror=0.0, hide_history=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn batch<'py>(
        &self,
        py: Python<'py>,
        seed: u64,
        selfplay: usize,
        teacher: usize,
        stockfish: usize,
        tablebase: usize,
        av: usize,
        mirror: f64,
        hide_history: f64,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        use numpy::{IntoPyArray, PyArrayMethods};
        let counts = [selfplay, teacher, stockfish, tablebase, av];
        let n: usize = counts.iter().sum();
        if n == 0 {
            return Err(value_err("bo'sh partiya so'raldi".into()));
        }
        let b = py
            .allow_threads(|| self.inner.batch(counts, seed, mirror, hide_history))
            .map_err(value_err)?;
        let d = pyo3::types::PyDict::new_bound(py);
        d.set_item("x", b.x.into_pyarray_bound(py).reshape([n, INPUT_SIZE])?)?;
        d.set_item("pi", b.pi.into_pyarray_bound(py).reshape([n, ACTION_SIZE])?)?;
        d.set_item(
            "legal",
            b.legal.into_pyarray_bound(py).reshape([n, ACTION_SIZE])?,
        )?;
        d.set_item("z", b.z.into_pyarray_bound(py))?;
        d.set_item("q", b.q.into_pyarray_bound(py))?;
        d.set_item("plies_left", b.plies_left.into_pyarray_bound(py))?;
        d.set_item("source", b.source.into_pyarray_bound(py))?;
        Ok(d)
    }

    #[pyo3(signature = (dir, rank=0, max_bytes=u64::MAX))]
    fn save(&mut self, py: Python<'_>, dir: &str, rank: usize, max_bytes: u64) -> PyResult<usize> {
        let inner = &mut self.inner;
        Ok(py.allow_threads(|| inner.save(std::path::Path::new(dir), rank, max_bytes))?)
    }

    fn ingest(&mut self, py: Python<'_>, path: &str) -> PyResult<usize> {
        let inner = &mut self.inner;
        Ok(py.allow_threads(|| inner.ingest(std::path::Path::new(path)))?)
    }

    #[pyo3(signature = (dir, rank=0, world=1))]
    #[allow(clippy::type_complexity)]
    fn load(
        &mut self,
        py: Python<'_>,
        dir: &str,
        rank: usize,
        world: usize,
    ) -> PyResult<(Vec<(&'static str, usize)>, Vec<String>, Vec<String>)> {
        let inner = &mut self.inner;
        let r = py.allow_threads(|| inner.load(std::path::Path::new(dir), rank, world))?;
        let loaded = crate::replay::SOURCE_NAMES
            .into_iter()
            .zip(r.loaded)
            .collect();
        Ok((loaded, r.corrupt, r.foreign))
    }
}

fn value_err(e: String) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e)
}

#[pyclass]
struct MatchGames {
    inner: crate::matchplay::MatchGames,
}

impl MatchGames {
    fn check(&self, idx: &[usize]) -> PyResult<()> {
        let n = self.inner.len();
        match idx.iter().find(|&&i| i >= n) {
            Some(i) => Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "o'yin raqami {i} yo'q (jami {n})"
            ))),
            None => Ok(()),
        }
    }
}

#[pymethods]
impl MatchGames {
    #[new]
    fn new(starts: Vec<(Option<String>, Vec<String>)>) -> PyResult<Self> {
        let inner = crate::matchplay::MatchGames::new(starts).map_err(value_err)?;
        Ok(MatchGames { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn winner(&self, i: usize) -> PyResult<Option<i8>> {
        self.check(&[i])?;
        Ok(self.inner.winner(i))
    }

    fn hit_ply_cap(&self, i: usize) -> PyResult<bool> {
        self.check(&[i])?;
        Ok(self.inner.hit_ply_cap(i))
    }

    fn player(&self, i: usize) -> PyResult<i8> {
        self.check(&[i])?;
        Ok(self.inner.player(i))
    }

    fn fen(&self, i: usize) -> PyResult<String> {
        self.check(&[i])?;
        Ok(self.inner.fen(i))
    }

    fn start(&self, i: usize) -> PyResult<Option<String>> {
        self.check(&[i])?;
        Ok(self.inner.start(i))
    }

    fn moves(&self, i: usize) -> PyResult<Vec<String>> {
        self.check(&[i])?;
        Ok(self.inner.moves(i))
    }

    fn apply_uci(&mut self, i: usize, uci: &str) -> PyResult<()> {
        self.check(&[i])?;
        self.inner.apply_uci(i, uci).map_err(value_err)
    }

    fn apply_random(&mut self, idx: Vec<usize>, seed: u64) -> PyResult<()> {
        self.check(&idx)?;
        self.inner.apply_random(&idx, seed).map_err(value_err)
    }

    fn apply_tablebase(&mut self, idx: Vec<usize>, tb: &Tablebase) -> PyResult<()> {
        self.check(&idx)?;
        self.inner
            .apply_tablebase(&idx, &tb.inner)
            .map_err(value_err)
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        idx: Vec<usize>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        use numpy::IntoPyArray;
        self.check(&idx)?;
        let v = py.allow_threads(|| self.inner.encode(&idx));
        Ok(ndarray_from_vec(v, idx.len(), INPUT_SIZE).into_pyarray_bound(py))
    }

    fn apply_policy(
        &mut self,
        idx: Vec<usize>,
        logits: numpy::PyReadonlyArray2<f32>,
    ) -> PyResult<()> {
        self.check(&idx)?;
        let a = logits.as_array();
        if a.shape() != [idx.len(), ACTION_SIZE] {
            return Err(value_err(format!(
                "logits shakli {:?}, kutilgan [{}, {ACTION_SIZE}]",
                a.shape(),
                idx.len()
            )));
        }
        let sl = logits
            .as_slice()
            .map_err(|_| value_err("logits uzluksiz massiv bo'lishi kerak".into()))?;
        self.inner.apply_policy(&idx, sl).map_err(value_err)
    }
}

fn check_apply_shapes(
    what: &str,
    pending: usize,
    logits: &numpy::PyReadonlyArray2<f32>,
    values: &numpy::PyReadonlyArray1<f32>,
) -> PyResult<()> {
    let la = logits.as_array();
    let va = values.as_array();
    let ld = la.shape();
    let vd = va.shape();
    if ld[0] != pending || ld[1] != ACTION_SIZE || vd[0] != pending {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{}: shakl mos emas — logits [{}, {}] va values [{}] berildi, lekin [{}, {}] va [{}] kutilgan (oxirgi collect() qaytargan barglar soni)",
            what, ld[0], ld[1], vd[0], pending, ACTION_SIZE, pending
        )));
    }
    Ok(())
}

fn ndarray_from_vec(v: Vec<f32>, rows: usize, cols: usize) -> numpy::ndarray::Array2<f32> {
    if rows == 0 {
        return numpy::ndarray::Array2::zeros((0, cols));
    }
    numpy::ndarray::Array2::from_shape_vec((rows, cols), v).expect("ndarray shakli mos kelmadi")
}

#[pyclass]
struct Searcher {
    inner: RustSearcher,
}

#[pymethods]
impl Searcher {
    #[new]
    #[pyo3(signature = (sims=800, c_puct=1.6, fpu=0.2, leaves_per_wave=8))]
    fn new(sims: u32, c_puct: f64, fpu: f64, leaves_per_wave: u32) -> Self {
        Searcher {
            inner: RustSearcher::new(sims, c_puct, fpu, leaves_per_wave),
        }
    }

    #[pyo3(signature = (fen=None, moves=None))]
    fn set_position(&mut self, fen: Option<&str>, moves: Option<Vec<String>>) -> PyResult<()> {
        let mv = moves.unwrap_or_default();
        self.inner
            .set_position(fen, &mv)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn set_sims(&mut self, sims: u32) {
        self.inner.set_sims(sims);
    }

    fn new_game(&mut self) {
        self.inner.new_game();
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn collect<'py>(&mut self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f32>> {
        use numpy::IntoPyArray;
        let v = py.allow_threads(|| self.inner.collect());
        let m = v.len() / INPUT_SIZE;
        ndarray_from_vec(v, m, INPUT_SIZE).into_pyarray_bound(py)
    }

    fn apply(
        &mut self,
        py: Python<'_>,
        logits: numpy::PyReadonlyArray2<f32>,
        values: numpy::PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        check_apply_shapes("Searcher.apply", self.inner.pending_len(), &logits, &values)?;
        let lg = logits.as_slice()?;
        let vl = values.as_slice()?;
        py.allow_threads(|| self.inner.apply(lg, vl));
        Ok(())
    }

    fn best_move(&self) -> Option<String> {
        self.inner.best_move()
    }

    fn check_integrity(&self) -> (u64, u64) {
        self.inner.check_integrity()
    }

    fn root_visits(&self) -> Vec<(u32, u32)> {
        self.inner.root_visits()
    }

    fn root_q(&self) -> f64 {
        self.inner.root_q()
    }

    fn fen(&self) -> String {
        self.inner.fen()
    }
}

#[pymodule]
fn chess_engine_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GameState>()?;
    m.add_class::<SelfPlayForest>()?;
    m.add_class::<Searcher>()?;
    m.add_class::<Tablebase>()?;
    m.add_class::<EvalStream>()?;
    m.add_class::<Lessons>()?;
    m.add_function(wrap_pyfunction!(count_records, m)?)?;
    m.add_class::<MatchGames>()?;
    m.add_class::<Replay>()?;
    m.add_function(wrap_pyfunction!(action_size, m)?)?;
    m.add_function(wrap_pyfunction!(action_squares, m)?)?;
    m.add_function(wrap_pyfunction!(input_size, m)?)?;
    m.add_function(wrap_pyfunction!(sq_features, m)?)?;
    m.add_function(wrap_pyfunction!(global_features, m)?)?;
    m.add_function(wrap_pyfunction!(max_plies, m)?)?;
    Ok(())
}
