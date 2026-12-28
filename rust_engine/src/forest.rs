use std::sync::Arc;
use crate::mcts::Tree;
use crate::play::Game;
use crate::board::Board;
use crate::types::Color;
use crate::replay::Sample;
use crate::egtb::Tablebase;
use crate::encoding::{move_to_action, Mailbox, ACTION_SIZE, INPUT_SIZE};

struct PendingLeaf {
    slot: usize,
    path: Vec<usize>,
    leaf_idx: usize,
    game: Game,
    is_root: bool,
    legal: Vec<u32>,
}

pub struct Record {
    pub board: Board,
    pub history: Vec<Mailbox>,
    pub actions: Vec<u32>,
    pub pi: Vec<f32>,
    pub player: i8,

    pub z: i8,

    pub q: f32,
    pub plies_left: u32,

    pub rep2: bool,
    pub rep3: bool,
}

impl Record {
    fn into_sample(self) -> Sample {
        Sample {
            board: self.board,
            history: self.history,
            rep2: self.rep2,
            rep3: self.rep3,
            policy: self.actions.into_iter().zip(self.pi).collect(),
            z: self.z as u8,
            q: self.q,
            plies_left: self.plies_left,
        }
    }
}

#[derive(Debug)]
enum Phase {
    NeedRoot,
    Searching,
    Done,
}

struct Slot {
    game: Game,
    tree: Tree,
    sims_done: u32,
    phase: Phase,
    records: Vec<Record>,
    noise_added: bool,
    rng: Rng,

    allow_resign: bool,

    would_resign: Option<i8>,

    target_sims: u32,
    record_move: bool,
}

fn pick_budget(rng: &mut Rng, full: u32, fast: u32, full_prob: f64) -> (u32, bool) {
    if fast == 0 || fast >= full || full_prob >= 1.0 {
        return (full, true);
    }
    if rng.next_f64() < full_prob {
        (full, true)
    } else {
        (fast.max(1), false)
    }
}

impl Slot {
    fn prune_root_visits(&self, c_puct: f64, fpu: f64, forced_k: f64) -> Vec<(u32, u32)> {
        if forced_k <= 0.0 {
            return self.tree.root_visits();
        }
        self.tree.pruned_root_visits(c_puct, fpu, forced_k)
    }

    fn collect_leaves(
        &mut self,
        sims: u32,
        c_puct: f64,
        fpu: f64,
        forced_k: f64,
        leaves_per_wave: u32,
    ) -> Vec<PendingLeaf> {
        let mut pending = Vec::new();
        match self.phase {
            Phase::NeedRoot => {
                let game = self.game.clone();
                self.add_leaf(vec![0], 0, game, true, &mut pending);
            }
            Phase::Searching => {
                let budget = if self.target_sims == 0 {
                    sims
                } else {
                    self.target_sims
                };
                if self.sims_done >= budget {
                    return pending;
                }
                let fk = if self.record_move { forced_k } else { 0.0 };
                let n = leaves_per_wave.min(budget - self.sims_done);
                for _ in 0..n {
                    self.collect_one_leaf(c_puct, fpu, fk, &mut pending);
                }
            }
            Phase::Done => {}
        }
        pending
    }

    fn collect_one_leaf(
        &mut self,
        c_puct: f64,
        fpu: f64,
        forced_k: f64,
        pending: &mut Vec<PendingLeaf>,
    ) {
        let mut game = self.game.clone();
        let (path, node_idx) = self.tree.descend_forced(&mut game, c_puct, fpu, forced_k);
        let leaf = &self.tree.nodes[node_idx];
        if let Some(tv) = leaf.terminal {
            let lp = leaf.player;
            self.tree.backprop(&path, lp, tv as f64, true);
            self.sims_done += 1;
            return;
        }
        if leaf.pending {
            self.tree.revert_virtual(&path);
            return;
        }
        self.add_leaf(path, node_idx, game, false, pending);
    }

    fn add_leaf(
        &mut self,
        path: Vec<usize>,
        leaf_idx: usize,
        game: Game,
        is_root: bool,
        pending: &mut Vec<PendingLeaf>,
    ) {
        let winner = game.winner();
        if let Some(w) = winner {
            let player = game.player();
            let tv = if w == 0 {
                0.0
            } else if w == player {
                1.0
            } else {
                -1.0
            };
            self.tree.nodes[leaf_idx].player = player;
            self.tree.nodes[leaf_idx].terminal = Some(tv as f32);
            self.tree.backprop(&path, player, tv, true);
            if is_root {
                self.phase = Phase::Searching;
                self.noise_added = true;
                self.sims_done = u32::MAX;
            } else {
                self.sims_done += 1;
            }
            return;
        }
        if self.tree.nodes[leaf_idx].expanded {
            self.tree.revert_virtual(&path);
            if !is_root {
                self.sims_done += 1;
            }
            return;
        }
        let player = game.player();
        self.tree.nodes[leaf_idx].player = player;
        self.tree.nodes[leaf_idx].pending = true;
        let legal = game.legal_actions();
        pending.push(PendingLeaf {
            slot: usize::MAX,
            path,
            leaf_idx,
            game,
            is_root,
            legal,
        });
    }

    fn add_dirichlet_noise(&mut self, dir_alpha: f64, dir_eps: f64) {
        let n = self.tree.nodes[0].children.len();
        if n == 0 {
            return;
        }
        let noise = self.rng.dirichlet(dir_alpha, n);
        let child_indices: Vec<u32> = self.tree.nodes[0]
            .children
            .iter()
            .map(|&(_, ci)| ci)
            .collect();
        for (k, ci) in child_indices.iter().enumerate() {
            let pr = self.tree.nodes[*ci as usize].prior;
            self.tree.nodes[*ci as usize].prior =
                ((1.0 - dir_eps) * pr as f64 + dir_eps * noise[k]) as f32;
        }
    }
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Rng(if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let u = self.next_f64().max(1e-12);
            return self.gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let mut x;
            let mut v;
            loop {
                x = self.normal();
                v = 1.0 + c * x;
                if v > 0.0 {
                    break;
                }
            }
            v = v * v * v;
            let u = self.next_f64().max(1e-12);
            if u < 1.0 - 0.0331 * x * x * x * x {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn dirichlet(&mut self, alpha: f64, n: usize) -> Vec<f64> {
        let mut s = 0.0;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let g = self.gamma(alpha).max(1e-12);
            out.push(g);
            s += g;
        }
        for x in out.iter_mut() {
            *x /= s;
        }
        out
    }
}

enum Starts {
    Random,
    Book(Vec<Vec<u32>>),
    Boards(Vec<Board>),
}

pub struct SelfPlayForest {
    slots: Vec<Slot>,
    sims: u32,
    fast_sims: u32,
    full_prob: f64,
    forced_k: f64,
    c_puct: f64,
    dir_alpha: f64,
    dir_eps: f64,
    temp_moves: u32,
    temp_linear: bool,
    temp_endgame: f64,
    fpu: f64,
    resign_threshold: f64,
    resign_playthrough: f64,
    opening_random_plies: u32,
    starts: Starts,
    leaves_per_wave: u32,
    target_games: u32,
    started_games: u32,
    finished_games: u32,
    all_records: Vec<Record>,
    rng: Rng,
    pending: Vec<PendingLeaf>,
    tablebase: Option<Arc<Tablebase>>,
    lessons: Vec<Sample>,
    pub white_wins: u32,
    pub black_wins: u32,
    pub draws: u32,
    pub total_plies: u64,
    pub tb_games: u32,
    pub tb_lessons: u64,
    pub resigned_games: u32,
    pub resign_checked: u32,
    pub resign_false_positives: u32,
}

impl SelfPlayForest {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_parallel: u32,
        target_games: u32,
        sims: u32,
        c_puct: f64,
        dir_alpha: f64,
        dir_eps: f64,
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
    ) -> SelfPlayForest {
        let mut rng = Rng::new(seed);
        let n = if target_games == 0 {
            0
        } else {
            n_parallel.max(1).min(target_games) as usize
        };
        let mut slots = Vec::with_capacity(n);
        let mut started = 0;
        for _ in 0..n {
            slots.push(Self::new_slot(
                &mut rng,
                opening_random_plies,
                &Starts::Random,
                resign_playthrough,
            ));
            started += 1;
        }
        SelfPlayForest {
            slots,
            sims,
            fast_sims,
            full_prob,
            forced_k,
            c_puct,
            dir_alpha,
            dir_eps,
            temp_moves,
            temp_linear,
            temp_endgame: 0.0,
            fpu,
            resign_threshold,
            resign_playthrough,
            opening_random_plies,
            starts: Starts::Random,
            leaves_per_wave,
            target_games,
            started_games: started,
            finished_games: 0,
            all_records: Vec::new(),
            rng,
            pending: Vec::new(),
            tablebase: None,
            lessons: Vec::new(),
            white_wins: 0,
            black_wins: 0,
            draws: 0,
            total_plies: 0,
            tb_games: 0,
            tb_lessons: 0,
            resigned_games: 0,
            resign_checked: 0,
            resign_false_positives: 0,
        }
    }

    pub fn set_openings(&mut self, openings: &[Vec<String>]) -> Result<(), String> {
        let lines = openings
            .iter()
            .map(|line| {
                let mut board = Board::startpos();
                line.iter()
                    .map(|uci| {
                        let mv = board.legal_moves().into_iter().find(|m| m.to_uci() == *uci);
                        let mv = mv.ok_or_else(|| format!("debyutda noqonuniy yurish: {uci}"))?;
                        let a = move_to_action(&mv, board.turn == Color::Black) as u32;
                        board.make_move(mv);
                        Ok(a)
                    })
                    .collect()
            })
            .collect::<Result<_, String>>()?;
        self.restart_with(Starts::Book(lines));
        Ok(())
    }

    pub fn set_start_fens(&mut self, fens: &[String]) -> Result<(), String> {
        let boards = fens
            .iter()
            .map(|f| Board::from_fen(f).map_err(|e| format!("noto'g'ri FEN {f:?}: {e}")))
            .collect::<Result<Vec<_>, String>>()?;
        if boards.is_empty() {
            return Err("boshlang'ich pozitsiyalar ro'yxati bo'sh".into());
        }
        self.restart_with(Starts::Boards(boards));
        Ok(())
    }

    fn restart_with(&mut self, starts: Starts) {
        self.starts = starts;
        for slot in &mut self.slots {
            *slot = Self::new_slot(
                &mut self.rng,
                self.opening_random_plies,
                &self.starts,
                self.resign_playthrough,
            );
        }
    }

    pub fn set_sims(&mut self, sims: u32) {
        let old = self.sims;
        for slot in &mut self.slots {
            if slot.target_sims == 0 {
                slot.target_sims = old;
            }
        }
        self.sims = sims.max(1);
    }

    pub fn set_resign_threshold(&mut self, threshold: f64) {
        self.resign_threshold = threshold;
    }

    pub fn finished_games(&self) -> u32 {
        self.finished_games
    }

    fn tau_at(&self, ply: u32) -> f64 {
        if self.temp_linear {
            (1.0 - ply as f64 / (2.0 * self.temp_moves.max(1) as f64)).max(self.temp_endgame)
        } else if ply < self.temp_moves {
            1.0
        } else {
            self.temp_endgame
        }
    }

    pub fn set_temp_endgame(&mut self, tau: f64) {
        self.temp_endgame = tau.clamp(0.0, 1.0);
    }

    pub fn set_tablebase(&mut self, tb: Arc<Tablebase>) {
        self.tablebase = Some(tb);
    }

    fn teach(&mut self, slot_idx: usize) -> bool {
        let Some(tb) = self.tablebase.clone() else {
            return false;
        };
        let slot = &mut self.slots[slot_idx];
        let rng = &mut slot.rng;
        let lessons = tb.teach(&mut slot.game, |n| {
            ((rng.next_f64() * n as f64) as usize).min(n - 1)
        });
        if lessons.is_empty() {
            return false;
        }
        self.tb_lessons += lessons.len() as u64;
        self.lessons.extend(lessons);
        let Some(winner) = self.slots[slot_idx].game.winner() else {
            return false;
        };
        self.tb_games += 1;
        self.finalize_slot_inner(slot_idx, winner, winner != 0);
        true
    }

    fn new_slot(
        rng: &mut Rng,
        opening_random_plies: u32,
        starts: &Starts,
        resign_playthrough: f64,
    ) -> Slot {
        let slot_seed = rng.next_u64();
        let allow_resign = rng.next_f64() >= resign_playthrough;
        let game = match starts {
            Starts::Random => Self::random_opening(rng, opening_random_plies),
            Starts::Book(lines) => Self::book_opening(rng, lines),
            Starts::Boards(boards) => {
                let k = ((rng.next_f64() * boards.len() as f64) as usize).min(boards.len() - 1);
                Game::from_board(boards[k].clone())
            }
        };
        Slot {
            game,
            tree: Tree::new(),
            sims_done: 0,
            phase: Phase::NeedRoot,
            records: Vec::new(),
            noise_added: false,
            rng: Rng::new(slot_seed),
            allow_resign,
            would_resign: None,
            target_sims: 0,
            record_move: true,
        }
    }

    fn book_opening(rng: &mut Rng, openings: &[Vec<u32>]) -> Game {
        let mut pick = |n: usize| ((rng.next_f64() * n as f64) as usize).min(n - 1);
        let line = &openings[pick(openings.len())];
        let mut game = Game::new();
        for &a in &line[..pick(line.len() + 1)] {
            game.apply(a).expect("debyut set_openings da tekshirilgan");
        }
        game
    }

    fn random_opening(rng: &mut Rng, plies: u32) -> Game {
        let mut game = Game::new();
        for _ in 0..plies {
            let acts = game.legal_actions();
            if acts.is_empty() {
                break;
            }
            let idx = (rng.next_f64() * acts.len() as f64) as usize;
            let a = acts[idx.min(acts.len() - 1)];
            let prev = game.clone();
            if game.apply(a).is_err() || game.winner().is_some() {
                game = prev;
                break;
            }
        }
        game
    }

    pub fn is_done(&self) -> bool {
        self.finished_games >= self.target_games && self.slots.is_empty()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn seed_single_fen(&mut self, fen: &str) -> bool {
        match Board::from_fen(fen) {
            Ok(board) => {
                let game = Game::from_board(board);
                self.slots = vec![Slot {
                    game,
                    tree: Tree::new(),
                    sims_done: 0,
                    phase: Phase::NeedRoot,
                    records: Vec::new(),
                    noise_added: false,
                    rng: Rng::new(self.rng.next_u64()),
                    allow_resign: false,
                    would_resign: None,
                    target_sims: 0,
                    record_move: true,
                }];
                self.target_games = 1;
                self.started_games = 1;
                self.finished_games = 0;
                self.all_records.clear();
                if self.slots[0].game.winner().is_none() && self.teach(0) {
                    self.replace_done_slots();
                }
                true
            }
            Err(_) => false,
        }
    }

    pub fn collect(&mut self) -> Vec<f32> {
        use rayon::prelude::*;
        let leaves_per_wave = self.leaves_per_wave;
        let c_puct = self.c_puct;
        let fpu = self.fpu;
        let forced_k = self.forced_k;
        let sims = self.sims;
        let per_slot: Vec<Vec<PendingLeaf>> = self
            .slots
            .par_iter_mut()
            .map(|slot| slot.collect_leaves(sims, c_puct, fpu, forced_k, leaves_per_wave))
            .collect();
        self.pending.clear();
        for (slot_idx, leaves) in per_slot.into_iter().enumerate() {
            for mut pl in leaves {
                pl.slot = slot_idx;
                self.pending.push(pl);
            }
        }
        let encoded: Vec<Vec<f32>> = self.pending.par_iter().map(|p| p.game.encode()).collect();
        let mut out = Vec::with_capacity(encoded.len() * INPUT_SIZE);
        for e in encoded {
            out.extend_from_slice(&e);
        }
        out
    }

    pub fn apply(&mut self, logits: &[f32], values: &[f32]) {
        let pend = std::mem::take(&mut self.pending);
        for (i, p) in pend.iter().enumerate() {
            let off = i * ACTION_SIZE;
            let lg = &logits[off..off + ACTION_SIZE];
            let v = values[i] as f64;
            self.expand_and_backprop(p, lg, v);
        }
        self.advance_finished_slots();
    }

    fn expand_and_backprop(&mut self, p: &PendingLeaf, logits: &[f32], value: f64) {
        let slot_idx = p.slot;
        let leaf_idx = p.leaf_idx;
        let leaf_player = self.slots[slot_idx].tree.nodes[leaf_idx].player;
        self.slots[slot_idx].tree.expand(leaf_idx, &p.legal, logits);
        if p.is_root {
            let dir_alpha = self.dir_alpha;
            let dir_eps = self.dir_eps;
            if self.slots[slot_idx].record_move {
                self.slots[slot_idx].add_dirichlet_noise(dir_alpha, dir_eps);
            }
            let slot = &mut self.slots[slot_idx];
            slot.phase = Phase::Searching;
            slot.noise_added = true;
            slot.tree.backprop(&p.path, leaf_player, value, false);
            return;
        }
        self.slots[slot_idx]
            .tree
            .backprop(&p.path, leaf_player, value, true);
        self.slots[slot_idx].sims_done += 1;
    }

    fn advance_finished_slots(&mut self) {
        let sims = self.sims;
        let full_sims = self.sims;
        let fast_sims = self.fast_sims;
        let full_prob = self.full_prob;
        for slot_idx in 0..self.slots.len() {
            let budget = if self.slots[slot_idx].target_sims == 0 {
                sims
            } else {
                self.slots[slot_idx].target_sims
            };
            let ready = matches!(self.slots[slot_idx].phase, Phase::Searching)
                && self.slots[slot_idx].sims_done >= budget;
            if !ready {
                continue;
            }
            #[cfg(test)]
            {
                let tr = &self.slots[slot_idx].tree;
                assert_eq!(
                    tr.nodes[0].vloss, 0,
                    "yurish tanlanayotganda root vloss nol emas"
                );
                for &(_, ci) in &tr.nodes[0].children {
                    assert_eq!(
                        tr.nodes[ci as usize].vloss, 0,
                        "yurish tanlanayotganda bola vloss nol emas"
                    );
                }
            }
            let visits =
                self.slots[slot_idx].prune_root_visits(self.c_puct, self.fpu, self.forced_k);
            if visits.is_empty() {
                let w = self.slots[slot_idx].game.winner().unwrap_or(0);
                self.finalize_slot_inner(slot_idx, w, true);
                continue;
            }
            let total: f64 = visits.iter().map(|&(_, v)| v as f64).sum();
            let actions: Vec<u32> = visits.iter().map(|&(a, _)| a).collect();
            let pi: Vec<f32> = visits
                .iter()
                .map(|&(_, v)| (v as f64 / total.max(1.0)) as f32)
                .collect();
            #[cfg(test)]
            {
                assert!(!pi.is_empty(), "bo'sh policy target");
                assert_eq!(pi.len(), actions.len(), "pi/actions uzunligi mos emas");
                let sum: f32 = pi.iter().sum();
                assert!(
                    (sum - 1.0).abs() < 1e-3,
                    "policy target normallanmagan: {sum} (ziyoratlar: {total})"
                );
                assert!(
                    pi.iter().all(|&v| v.is_finite() && v >= 0.0),
                    "nosog'lom pi"
                );
            }
            let player = self.slots[slot_idx].game.player();
            let rep2 = self.slots[slot_idx].game.is_twofold();
            let rep3 = self.slots[slot_idx].game.is_threefold();
            let root_value = self.slots[slot_idx].tree.root_q();
            let q = root_value as f32;
            let ply_now = self.slots[slot_idx].game.ply();
            if self.slots[slot_idx].record_move {
                let game = &self.slots[slot_idx].game;
                let (board, history) = (
                    game.board.clone(),
                    game.board_history.iter().map(|b| b.mailbox).collect(),
                );
                self.slots[slot_idx].records.push(Record {
                    board,
                    history,
                    actions: actions.clone(),
                    pi: pi.clone(),
                    player,
                    z: -1,
                    q,
                    plies_left: ply_now,
                    rep2,
                    rep3,
                });
            }
            if self.resign_threshold > -1.0
                && self.slots[slot_idx].record_move
                && root_value <= self.resign_threshold
            {
                if self.slots[slot_idx].allow_resign {
                    self.resigned_games += 1;
                    self.finalize_slot_inner(slot_idx, -player, false);
                    continue;
                } else if self.slots[slot_idx].would_resign.is_none() {
                    self.slots[slot_idx].would_resign = Some(player);
                }
            }
            let ply = self.slots[slot_idx].game.ply();
            let tau = self.tau_at(ply);
            let chosen = if tau <= 1e-3 {
                let mut best = visits[0];
                for &(a, v) in &visits {
                    if v > best.1 {
                        best = (a, v);
                    }
                }
                best.0
            } else if (tau - 1.0).abs() <= 1e-9 {
                let r = self.rng.next_f64() * total;
                let mut acc = 0.0;
                let mut sel = actions[0];
                for &(a, v) in &visits {
                    acc += v as f64;
                    if acc >= r {
                        sel = a;
                        break;
                    }
                }
                sel
            } else {
                let inv = 1.0 / tau;
                let weights: Vec<f64> = visits.iter().map(|&(_, v)| (v as f64).powf(inv)).collect();
                let wsum: f64 = weights.iter().sum();
                let r = self.rng.next_f64() * wsum;
                let mut acc = 0.0;
                let mut sel = actions[0];
                for (k, w) in weights.iter().enumerate() {
                    acc += w;
                    if acc >= r {
                        sel = visits[k].0;
                        break;
                    }
                }
                sel
            };
            let _ = self.slots[slot_idx].game.apply(chosen);
            if let Some(winner) = self.slots[slot_idx].game.winner() {
                self.finalize_slot_inner(slot_idx, winner, true);
                continue;
            }
            let ply = self.slots[slot_idx].game.ply();
            if self.teach(slot_idx) {
                continue;
            }
            let (dir_alpha, dir_eps) = (self.dir_alpha, self.dir_eps);
            let slot = &mut self.slots[slot_idx];
            let taught = slot.game.ply() > ply;
            let reused = if taught {
                None
            } else {
                slot.tree.reroot(chosen)
            };
            let (budget, record) = pick_budget(&mut slot.rng, full_sims, fast_sims, full_prob);
            slot.target_sims = budget;
            slot.record_move = record;
            slot.sims_done = 0;
            slot.noise_added = reused.is_some();
            match reused {
                Some(t) => {
                    slot.tree = t;
                    if record {
                        slot.add_dirichlet_noise(dir_alpha, dir_eps);
                    }
                    slot.phase = Phase::Searching;
                }
                None => {
                    slot.tree = Tree::new();
                    slot.phase = Phase::NeedRoot;
                }
            }
        }
        self.replace_done_slots();
    }

    fn finalize_slot_inner(&mut self, slot_idx: usize, winner: i8, length_known: bool) {
        let plies = self.slots[slot_idx].game.ply() as u64;
        if let Some(p) = self.slots[slot_idx].would_resign {
            self.resign_checked += 1;
            if winner != -p {
                self.resign_false_positives += 1;
            }
        }
        let records = std::mem::take(&mut self.slots[slot_idx].records);
        for mut rec in records {
            let z = if winner == 0 {
                1u8
            } else if winner == rec.player {
                0u8
            } else {
                2u8
            };
            rec.z = z as i8;
            rec.plies_left = if length_known {
                (plies as u32).saturating_sub(rec.plies_left).max(1)
            } else {
                0
            };
            self.all_records.push(rec);
        }
        self.total_plies += plies;
        match winner {
            1 => self.white_wins += 1,
            -1 => self.black_wins += 1,
            _ => self.draws += 1,
        }
        self.finished_games += 1;
        self.slots[slot_idx].phase = Phase::Done;
    }

    fn replace_done_slots(&mut self) {
        let mut i = 0;
        while i < self.slots.len() {
            if matches!(self.slots[i].phase, Phase::Done) {
                if self.started_games < self.target_games {
                    self.slots[i] = Self::new_slot(
                        &mut self.rng,
                        self.opening_random_plies,
                        &self.starts,
                        self.resign_playthrough,
                    );
                    self.started_games += 1;
                } else {
                    self.slots.remove(i);
                    continue;
                }
            }
            i += 1;
        }
    }

    pub fn take_records(&mut self) -> Vec<Record> {
        std::mem::take(&mut self.all_records)
    }

    pub fn take_samples(&mut self) -> Vec<Sample> {
        self.take_records()
            .into_iter()
            .map(Record::into_sample)
            .collect()
    }

    pub fn take_lessons(&mut self) -> Vec<Sample> {
        std::mem::take(&mut self.lessons)
    }

    pub fn check_integrity(&self) -> (u64, u64) {
        let mut checked = 0u64;
        let mut errors = 0u64;
        for slot in &self.slots {
            let n = slot.tree.nodes.len();
            for node in &slot.tree.nodes {
                checked += 1;
                let mut seen = std::collections::HashSet::new();
                for &(a, ci) in &node.children {
                    if !seen.insert(a) {
                        errors += 1;
                    }
                    if ci as usize >= n {
                        errors += 1;
                    }
                }
                if node.expanded && node.terminal.is_none() && node.children.is_empty() {
                    errors += 1;
                }
            }
        }
        (checked, errors)
    }
}

#[cfg(test)]
mod deadlock_tests {
    use super::*;
    use crate::encoding::ACTION_SIZE;

    fn drive_selfplay(ngames: u32, parallel: u32, sims: u32, max_waves: u64) -> bool {
        let mut f = SelfPlayForest::new(
            parallel, ngames, sims, 1.6, 0.3, 0.25, 15, 6, 8, 42, false, 0.2, -1.0, 0.0, 0, 1.0,
            0.0,
        );
        let mut waves = 0u64;
        while !f.is_done() {
            let x = f.collect();
            let m = x.len() / INPUT_SIZE;
            if m == 0 {
                f.apply(&[], &[]);
            } else {
                f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            }
            waves += 1;
            if waves > max_waves {
                return false;
            }
        }
        f.white_wins + f.black_wins + f.draws == ngames
    }

    #[test]
    fn selfplay_no_deadlock_small_sims() {
        assert!(drive_selfplay(8, 8, 20, 100_000), "deadlock: kichik sims");
    }

    #[test]
    fn selfplay_no_deadlock_large_sims() {
        assert!(drive_selfplay(8, 8, 200, 500_000), "deadlock: katta sims");
    }

    #[test]
    fn selfplay_no_deadlock_min_sims() {
        assert!(drive_selfplay(8, 8, 1, 50_000), "deadlock: minimal sims");
    }

    #[test]
    fn terminal_seed_position_terminates() {
        for fen in [
            "k7/8/1Q6/2K5/8/8/8/8 b - - 0 1",
            "6k1/5ppp/8/6N1/8/8/8/6KR w - - 0 1",
            "rn1qkbnr/pppp1ppp/8/4p3/6Pb/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        ] {
            let mut f = SelfPlayForest::new(
                1, 1, 8, 1.6, 0.3, 0.25, 4, 0, 4, 1, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
            );
            assert!(f.seed_single_fen(fen), "seed: {}", fen);
            let mut waves = 0u64;
            while !f.is_done() {
                let x = f.collect();
                let m = x.len() / INPUT_SIZE;
                if m == 0 {
                    f.apply(&[], &[]);
                } else {
                    f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
                }
                waves += 1;
                assert!(waves < 100_000, "cheksiz sikl: {}", fen);
            }
            assert_eq!(
                f.white_wins + f.black_wins + f.draws,
                1,
                "o'yin hisoblanmadi: {}",
                fen
            );
        }
    }

    fn material_values(x: &[f32]) -> Vec<f32> {
        const VAL: [f32; 6] = [1.0, 3.0, 3.0, 5.0, 9.0, 0.0];
        let m = x.len() / INPUT_SIZE;
        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            let base = i * INPUT_SIZE;
            let mut diff = 0.0f32;
            for sq in 0..64 {
                let o = base + sq * crate::encoding::SQ_FEATURES;
                for (k, v) in VAL.iter().enumerate() {
                    diff += x[o + k] * v;
                    diff -= x[o + 6 + k] * v;
                }
            }
            out.push((diff / 5.0).clamp(-1.0, 1.0));
        }
        out
    }

    #[test]
    fn resign_shortens_games_and_calibrates() {
        fn drive(resign: f64, playthrough: f64) -> (u64, u32, u32, u32) {
            let mut f = SelfPlayForest::new(
                8,
                16,
                24,
                1.6,
                0.3,
                0.25,
                6,
                6,
                8,
                9,
                false,
                0.2,
                resign,
                playthrough,
                0,
                1.0,
                0.0,
            );
            let mut waves = 0u64;
            while !f.is_done() {
                let x = f.collect();
                let m = x.len() / INPUT_SIZE;
                if m == 0 {
                    f.apply(&[], &[]);
                } else {
                    f.apply(&vec![0.0f32; m * ACTION_SIZE], &material_values(&x));
                }
                waves += 1;
                assert!(waves < 500_000, "cheksiz sikl");
            }
            assert_eq!(f.white_wins + f.black_wins + f.draws, 16);
            (
                f.total_plies,
                f.resigned_games,
                f.resign_checked,
                f.resign_false_positives,
            )
        }
        let (plies_off, resigned_off, _, _) = drive(-1.0, 0.0);
        let (plies_on, resigned_on, _, _) = drive(-0.9, 0.0);
        assert_eq!(
            resigned_off, 0,
            "resign o'chirilgan bo'lsa taslim bo'lmasligi kerak"
        );
        assert!(
            resigned_on > 0,
            "resign yoqilgan, lekin hech kim taslim bo'lmadi"
        );
        assert!(
            plies_on < plies_off,
            "resign o'yinlarni qisqartirmadi: {} >= {}",
            plies_on,
            plies_off
        );
        let (_, resigned_pt, checked_pt, fp_pt) = drive(-0.9, 1.0);
        assert_eq!(
            resigned_pt, 0,
            "playthrough o'yinda taslim bo'lmasligi kerak"
        );
        assert!(
            checked_pt > 0,
            "playthrough kalibrlash hisoblagichi ishlamadi"
        );
        assert!(fp_pt <= checked_pt, "false-positive > tekshirilgan");
    }

    #[test]
    fn linear_temperature_schedule_produces_games() {
        let mut f = SelfPlayForest::new(
            4, 8, 16, 1.6, 0.3, 0.25, 10, 4, 4, 77, true, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
        );
        let mut waves = 0u64;
        while !f.is_done() {
            let x = f.collect();
            let m = x.len() / INPUT_SIZE;
            if m == 0 {
                f.apply(&[], &[]);
            } else {
                f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            }
            waves += 1;
            assert!(waves < 500_000, "cheksiz sikl");
        }
        assert_eq!(f.white_wins + f.black_wins + f.draws, 8);
        let (_, errors) = f.check_integrity();
        assert_eq!(errors, 0);
    }

    #[test]
    fn linear_and_step_schedules_differ() {
        fn run(linear: bool) -> (u32, u32, u64) {
            let mut f = SelfPlayForest::new(
                4, 8, 16, 1.6, 0.3, 0.25, 10, 4, 4, 5, linear, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
            );
            let mut waves = 0u64;
            while !f.is_done() {
                let x = f.collect();
                let m = x.len() / INPUT_SIZE;
                if m == 0 {
                    f.apply(&[], &[]);
                } else {
                    f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
                }
                waves += 1;
                assert!(waves < 500_000);
            }
            (f.white_wins, f.draws, f.total_plies)
        }
        assert_ne!(
            run(true),
            run(false),
            "temperatura jadvali natijaga ta'sir qilmadi"
        );
    }

    #[test]
    fn rebuilds_tree_when_reroot_fails() {
        let mut f = SelfPlayForest::new(
            2, 4, 1, 1.6, 0.3, 0.25, 20, 4, 1, 11, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
        );
        let mut waves = 0u64;
        while !f.is_done() {
            let x = f.collect();
            let m = x.len() / INPUT_SIZE;
            if m == 0 {
                f.apply(&[], &[]);
            } else {
                f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            }
            let (_, errors) = f.check_integrity();
            assert_eq!(errors, 0, "reroot fallback daraxtni buzdi");
            waves += 1;
            assert!(waves < 500_000);
        }
        assert_eq!(f.white_wins + f.black_wins + f.draws, 4);
        assert!(!f.take_records().is_empty());
    }

    fn small_tb() -> Arc<Tablebase> {
        use crate::types::{Color::*, PieceType::*};
        let mut tb = Tablebase::new(5);
        tb.solve(vec![(White, King), (Black, King)]);
        for piece in [Queen, Rook, Bishop, Knight, Pawn] {
            tb.solve(vec![(White, King), (White, piece), (Black, King)]);
            tb.solve(vec![(Black, King), (Black, piece), (White, King)]);
        }
        Arc::new(tb)
    }

    fn play_with_teacher(fen: &str) -> SelfPlayForest {
        let mut f = SelfPlayForest::new(
            1, 1, 16, 1.6, 0.3, 0.0, 0, 0, 4, 9, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
        );
        f.set_tablebase(small_tb());
        assert!(f.seed_single_fen(fen), "seed qabul qilinmadi: {fen}");
        let mut waves = 0u64;
        while !f.is_done() {
            let m = f.collect().len() / INPUT_SIZE;
            f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            waves += 1;
            assert!(waves < 500_000, "o'yin tugamadi: {fen}");
        }
        f
    }

    #[test]
    fn teacher_plays_a_won_endgame_to_mate() {
        let fen = "8/8/8/4k3/8/8/4K3/R7 w - - 0 1";
        let (_, dtm) = small_tb().probe(&Board::from_fen(fen).unwrap()).unwrap();
        let mut f = play_with_teacher(fen);
        assert_eq!(
            (f.white_wins, f.draws, f.black_wins, f.tb_games),
            (1, 0, 0, 1)
        );
        assert_eq!(f.total_plies, dtm as u64, "eng tez mat bilan tugamadi");
        let lessons = f.take_lessons();
        assert_eq!(
            lessons.len(),
            dtm as usize,
            "har yurish dars bo'lishi kerak"
        );
        for (i, s) in lessons.iter().enumerate() {
            s.check().unwrap();
            assert_eq!(s.plies_left, dtm as u32 - i as u32);
            assert_eq!(s.z, if i % 2 == 0 { 0 } else { 2 });
            assert_eq!(s.board.halfmove_clock, i as u32, "50-yurish hisobi yo'q");
            assert_eq!(
                s.history.len(),
                i.min(crate::play::HISTORY_LEN),
                "tarix yo'q"
            );
        }
    }

    #[test]
    fn teacher_holds_a_draw_until_the_rules_end_it() {
        let mut f = play_with_teacher("8/8/8/8/3Pk1K1/8/8/8 w - - 0 1");
        assert_eq!(
            (f.white_wins, f.draws, f.black_wins, f.tb_games),
            (0, 1, 0, 1)
        );
        let lessons = f.take_lessons();
        assert!(!lessons.is_empty());
        assert!(lessons.iter().all(|s| s.z == 1 && s.plies_left == 0));
    }

    #[test]
    fn teacher_is_silent_until_it_knows_the_position() {
        let mut f = play_with_teacher("8/8/8/3rk3/8/8/8/R3K3 w - - 0 1");
        assert_eq!(f.white_wins + f.black_wins + f.draws, 1);
        let records = f.take_records();
        assert!(!records.is_empty(), "model o'ynamadi");
        assert!(records.iter().all(|r| r.board.all.count() == 4));
        assert!(f.take_lessons().iter().all(|s| s.board.all.count() == 3));
    }

    #[test]
    fn teacher_ignores_the_ply_limit() {
        let mut g = Game::from_board(Board::from_fen("8/8/8/4k3/8/8/4K3/R7 w - - 0 1").unwrap());
        g.ply_count = crate::play::MAX_PLIES - 1;
        small_tb().teach(&mut g, |_| 0);
        assert_eq!(g.winner(), Some(1), "mat o'rniga ply chegarasi ishladi");
    }

    #[test]
    fn tree_integrity_during_search() {
        let mut f = SelfPlayForest::new(
            8, 24, 60, 1.6, 0.3, 0.25, 12, 6, 8, 99, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
        );
        let mut total_checked = 0u64;
        let mut waves = 0u64;
        while !f.is_done() {
            let x = f.collect();
            let m = x.len() / INPUT_SIZE;
            if m == 0 {
                f.apply(&[], &[]);
            } else {
                f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            }
            let (checked, errors) = f.check_integrity();
            assert_eq!(errors, 0, "daraxt yaxlitligi buzildi (wave {})", waves);
            total_checked += checked;
            waves += 1;
            assert!(waves < 500_000);
        }
        assert!(total_checked > 1000, "juda kam tugun tekshirildi");
    }
}

#[cfg(test)]
mod opening_tests {
    use super::*;

    #[test]
    fn large_opening_randomization_terminates_with_playable_start() {
        for plies in [0u32, 8, 400, 600, 1200] {
            let f = SelfPlayForest::new(
                4, 4, 1, 1.6, 0.3, 0.25, 15, plies, 1, 7, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
            );
            assert_eq!(f.slots.len(), 4);
            for s in &f.slots {
                assert!(
                    s.game.winner().is_none(),
                    "selfplay plies={plies}: boshlang'ich pozitsiya allaqachon tugagan"
                );
                assert!(
                    !s.game.legal_actions().is_empty(),
                    "selfplay plies={plies}: qonuniy yurish yo'q"
                );
            }
        }
    }
}

#[cfg(test)]
mod rng_tests {
    use super::*;

    #[test]
    fn adjacent_seeds_produce_independent_streams() {
        for base in [0u64, 1, 2, 3, 10, 1000, 10_000, 1 << 40] {
            let mut a = Rng::new(base);
            let mut b = Rng::new(base + 1);
            let sa: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
            let sb: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
            assert_ne!(sa, sb, "urug' {base} va {} bir xil oqim berdi", base + 1);
        }
    }

    #[test]
    fn same_seed_still_reproduces_exactly() {
        let mut x = Rng::new(42);
        let mut y = Rng::new(42);
        let sx: Vec<u64> = (0..16).map(|_| x.next_u64()).collect();
        let sy: Vec<u64> = (0..16).map(|_| y.next_u64()).collect();
        assert_eq!(sx, sy, "bir xil urug' takrorlanmadi — determinizm buzildi");
    }

    #[test]
    fn adjacent_seeds_give_different_random_openings() {
        let fens = |seed: u64| -> Vec<String> {
            let f = SelfPlayForest::new(
                8, 8, 1, 1.6, 0.3, 0.25, 15, 10, 1, seed, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
            );
            f.slots.iter().map(|s| s.game.board.to_fen()).collect()
        };
        for base in [0u64, 2, 100] {
            assert_ne!(
                fens(base),
                fens(base + 1),
                "urug' {base} va {} bir xil debyutlarni berdi",
                base + 1
            );
        }
        assert_eq!(fens(7), fens(7), "bir xil urug' takrorlanmadi");
    }
}

#[cfg(test)]
mod playout_cap_tests {
    use super::*;
    use crate::encoding::ACTION_SIZE;

    fn run(fast_sims: u32, full_prob: f64) -> (usize, u32, u64) {
        let mut f = SelfPlayForest::new(
            8, 8, 32, 1.6, 0.3, 0.25, 15, 6, 4, 11, false, 0.2, -1.0, 0.0, fast_sims, full_prob,
            0.0,
        );
        let mut waves = 0u64;
        while !f.is_done() && waves < 200_000 {
            let x = f.collect();
            let m = x.len() / crate::encoding::INPUT_SIZE;
            if m > 0 {
                f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            }
            waves += 1;
        }
        let recs = f.take_records().len();
        (recs, f.finished_games, waves)
    }

    #[test]
    fn full_prob_one_records_every_move() {
        let (recs, games, _) = run(0, 1.0);
        assert_eq!(games, 8, "o'yinlar tugamadi");
        assert!(recs > 0, "yozuv yo'q");
    }

    #[test]
    fn playout_cap_reduces_records_and_waves() {
        let (full_recs, full_games, full_waves) = run(0, 1.0);
        let (cap_recs, cap_games, cap_waves) = run(8, 0.25);
        assert_eq!(full_games, 8);
        assert_eq!(cap_games, 8, "cap rejimida o'yinlar tugamadi");
        assert!(cap_recs > 0, "cap rejimida yozuv umuman yo'q");
        assert!(
            cap_recs < full_recs,
            "cap yozuvlarni kamaytirmadi: {cap_recs} vs {full_recs}"
        );
        assert!(
            cap_waves < full_waves,
            "cap hisobni kamaytirmadi: {cap_waves} vs {full_waves}"
        );
    }

    #[test]
    fn pick_budget_respects_probability() {
        let mut rng = Rng::new(7);
        let mut full = 0;
        for _ in 0..2000 {
            let (b, rec) = pick_budget(&mut rng, 100, 10, 0.25);
            if rec {
                assert_eq!(b, 100);
                full += 1;
            } else {
                assert_eq!(b, 10);
            }
        }
        let frac = full as f64 / 2000.0;
        assert!((frac - 0.25).abs() < 0.05, "ulush {frac:.3}, 0.25 kutilgan");
    }

    #[test]
    fn degenerate_settings_fall_back_to_full() {
        let mut rng = Rng::new(3);
        for (fast, prob) in [(0u32, 0.25), (100, 0.25), (10, 1.0)] {
            let (b, rec) = pick_budget(&mut rng, 100, fast, prob);
            assert_eq!((b, rec), (100, true), "fast={fast} prob={prob}");
        }
    }
}

#[cfg(test)]
mod forced_interaction_tests {
    use super::*;
    use crate::encoding::ACTION_SIZE;

    fn drive(f: &mut SelfPlayForest, max_waves: u64) -> (u64, u64) {
        let mut waves = 0u64;
        let mut empty = 0u64;
        while !f.is_done() && waves < max_waves {
            let x = f.collect();
            let m = x.len() / crate::encoding::INPUT_SIZE;
            if m == 0 {
                empty += 1;
            }
            f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            waves += 1;
        }
        (waves, empty)
    }

    fn run(fast_sims: u32, full_prob: f64, forced_k: f64) -> (usize, u32, u64) {
        let mut f = SelfPlayForest::new(
            8, 8, 48, 1.6, 0.3, 0.25, 20, 0, 8, 99, false, 0.2, -1.0, 0.0, fast_sims, full_prob,
            forced_k,
        );
        let (waves, _) = drive(&mut f, 200_000);
        (f.take_records().len(), f.finished_games, waves)
    }

    #[test]
    fn every_search_mode_terminates() {
        for (fs, fp, fk) in [
            (0u32, 1.0f64, 0.0f64),
            (0, 1.0, 2.0),
            (12, 0.25, 0.0),
            (12, 0.25, 2.0),
            (1, 0.01, 8.0),
        ] {
            let (recs, games, waves) = run(fs, fp, fk);
            assert_eq!(games, 8, "fast={fs} prob={fp} k={fk}: o'yinlar tugamadi");
            assert!(recs > 0, "fast={fs} prob={fp} k={fk}: yozuv yo'q");
            assert!(
                waves < 200_000,
                "fast={fs} prob={fp} k={fk}: to'lqin chegarasiga urildi"
            );
        }
    }

    #[test]
    fn empty_collect_must_still_be_applied_to_advance() {
        let mut f = SelfPlayForest::new(
            8, 8, 48, 1.6, 0.3, 0.25, 20, 0, 8, 99, false, 0.2, -1.0, 0.0, 12, 0.25, 2.0,
        );
        let mut waves = 0u64;
        let mut consecutive_empty = 0u64;
        while !f.is_done() && waves < 20_000 {
            let x = f.collect();
            let m = x.len() / crate::encoding::INPUT_SIZE;
            if m == 0 {
                consecutive_empty += 1;
                assert!(
                    consecutive_empty < 100,
                    "100 ta ketma-ket bo'sh to'lqin: apply(bo'sh) progress bermadi"
                );
            } else {
                consecutive_empty = 0;
            }
            f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            waves += 1;
        }
        assert_eq!(f.finished_games, 8, "o'yinlar tugamadi");
    }

    #[test]
    fn forcing_cost_on_game_length_stays_within_the_cap() {
        let (n_cap, g_cap, _) = run(12, 0.25, 0.0);
        let (n_both, g_both, _) = run(12, 0.25, 2.0);
        let per_cap = n_cap as f64 / g_cap as f64;
        let per_both = n_both as f64 / g_both as f64;
        assert!(
            per_both < per_cap * 4.0,
            "majburlash butun budjetni yedi: {per_both:.1} vs {per_cap:.1} yozuv/o'yin"
        );
    }

    #[test]
    fn pruned_target_stays_structurally_valid_under_forcing() {
        let mut f = SelfPlayForest::new(
            4, 4, 128, 1.6, 0.0, 0.0, 0, 0, 8, 7, false, 0.2, -1.0, 0.0, 0, 1.0, 2.0,
        );
        let _ = drive(&mut f, 200_000);
        let recs = f.take_records();
        assert!(!recs.is_empty(), "yozuv yo'q");
        for r in &recs {
            let sum: f32 = r.pi.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "pi normallanmagan: {sum}");
            assert!(
                r.pi.iter().all(|&v| v > 0.0),
                "pruning'dan keyin nol pi qoldi"
            );
            assert_eq!(r.pi.len(), r.actions.len(), "pi/actions uzunligi mos emas");
            let mut seen = r.actions.clone();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), r.actions.len(), "takrorlangan action");
        }
    }
}

#[cfg(test)]
mod pruning_invariant_tests {
    use super::*;
    use crate::encoding::ACTION_SIZE;

    #[test]
    fn driving_games_upholds_the_zero_vloss_invariant() {
        for forced_k in [0.0f64, 2.0] {
            let mut f = SelfPlayForest::new(
                4, 4, 64, 1.6, 0.3, 0.25, 10, 0, 8, 31, false, 0.2, -1.0, 0.0, 0, 1.0, forced_k,
            );
            let mut waves = 0u64;
            while !f.is_done() && waves < 200_000 {
                let x = f.collect();
                let m = x.len() / crate::encoding::INPUT_SIZE;
                f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
                waves += 1;
            }
            assert_eq!(f.finished_games, 4, "k={forced_k}: o'yinlar tugamadi");
            assert!(!f.take_records().is_empty(), "k={forced_k}: yozuv yo'q");
        }
    }
}

#[cfg(test)]
mod defect_regression_tests {
    use super::*;
    use crate::encoding::ACTION_SIZE;

    fn drive_forest(f: &mut SelfPlayForest) {
        let mut waves = 0u64;
        while !f.is_done() && waves < 400_000 {
            let x = f.collect();
            let m = x.len() / crate::encoding::INPUT_SIZE;
            f.apply(&vec![0.0f32; m * ACTION_SIZE], &vec![0.0f32; m]);
            waves += 1;
        }
    }

    #[test]
    fn resignation_under_playout_cap_terminates_cleanly() {
        let mut f = SelfPlayForest::new(
            8, 8, 64, 1.6, 0.3, 0.25, 10, 0, 8, 13, false, 0.2, -0.05, 0.0, 16, 0.25, 0.0,
        );
        drive_forest(&mut f);
        assert_eq!(f.finished_games, 8, "o'yinlar tugamadi");
        assert!(
            f.resigned_games <= 8,
            "taslim soni o'yin sonidan oshdi: {}",
            f.resigned_games
        );
    }

    #[test]
    fn resigned_games_mark_moves_left_as_unknown() {
        let mut f = SelfPlayForest::new(
            8, 8, 64, 1.6, 0.3, 0.25, 10, 0, 8, 13, false, 0.2, -0.05, 0.0, 0, 1.0, 0.0,
        );
        drive_forest(&mut f);
        let resigned = f.resigned_games;
        let recs = f.take_records();
        assert!(!recs.is_empty(), "yozuv yo'q");
        let zeros = recs.iter().filter(|r| r.plies_left == 0).count();
        if resigned > 0 {
            assert!(zeros > 0, "taslim bo'lgan, lekin 'noma'lum' target yo'q");
        }
        let mut g = SelfPlayForest::new(
            8, 8, 64, 1.6, 0.3, 0.25, 10, 0, 8, 13, false, 0.2, -1.0, 0.0, 0, 1.0, 0.0,
        );
        drive_forest(&mut g);
        let recs2 = g.take_records();
        assert!(!recs2.is_empty(), "taslimsiz yozuv yo'q");
        assert!(
            recs2.iter().all(|r| r.plies_left >= 1),
            "taslimsiz o'yinda 'noma'lum' target paydo bo'ldi"
        );
    }

    #[test]
    fn low_budget_forcing_changes_nothing() {
        let run = |k: f64| -> (usize, u32, u32, u64) {
            let mut f = SelfPlayForest::new(
                8, 8, 32, 1.6, 0.3, 0.25, 10, 0, 8, 71, false, 0.2, -1.0, 0.0, 0, 1.0, k,
            );
            drive_forest(&mut f);
            let recs = f.take_records();
            let width: usize = recs.iter().map(|r| r.actions.len()).sum();
            (recs.len(), f.finished_games, f.draws, width as u64)
        };
        assert_eq!(
            run(0.0),
            run(2.0),
            "past budjetda majburlash natijani o'zgartirdi"
        );
    }

    #[test]
    fn pruning_zeroes_pi_but_keeps_every_action() {
        for k in [0.0f64, 2.0] {
            let mut f = SelfPlayForest::new(
                4, 4, 256, 1.6, 0.0, 0.0, 0, 0, 8, 91, false, 0.2, -1.0, 0.0, 0, 1.0, k,
            );
            drive_forest(&mut f);
            let recs = f.take_records();
            assert!(!recs.is_empty(), "k={k}: yozuv yo'q");
            for r in &recs {
                let sum: f32 = r.pi.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3, "k={k}: pi normallanmagan ({sum})");
                assert_eq!(r.pi.len(), r.actions.len(), "k={k}: uzunlik mos emas");
                assert!(r.pi.iter().any(|&v| v > 0.0), "k={k}: barcha pi nol");
            }
        }
    }
}

#[cfg(test)]
mod continuous_tests {
    use super::*;

    fn forest(parallel: u32, games: u32, sims: u32) -> SelfPlayForest {
        SelfPlayForest::new(
            parallel, games, sims, 1.6, 0.3, 0.25, 4, 8, 4, 5, false, 0.2, -1.0, 0.1, 0, 1.0, 0.0,
        )
    }

    fn wave(f: &mut SelfPlayForest) -> usize {
        let x = f.collect();
        let n = x.len() / INPUT_SIZE;
        f.apply(&vec![0.0; n * ACTION_SIZE], &vec![0.0; n]);
        n
    }

    #[test]
    fn endgame_temperature_applies_after_the_opening_only() {
        let mut f = forest(1, 1, 4);
        let cut = f.temp_moves;
        assert_eq!(
            f.tau_at(cut),
            0.0,
            "standart: debyutdan keyin eng ko'p ziyoratli yurish"
        );
        f.set_temp_endgame(0.3);
        assert_eq!(f.tau_at(0), 1.0);
        assert_eq!(f.tau_at(cut.saturating_sub(1)), 1.0);
        assert_eq!(f.tau_at(cut), 0.3);
        assert_eq!(f.tau_at(400), 0.3);
        f.set_temp_endgame(5.0);
        assert_eq!(f.tau_at(400), 1.0, "harorat 0..1 oralig'ida qisiladi");
    }

    #[test]
    fn games_start_from_the_given_positions_only() {
        let fens = [
            "8/8/8/4k3/8/8/4K3/R7 w - - 0 1",
            "8/8/3k4/8/8/2Q5/8/3K4 w - - 0 1",
        ];
        let starts: Vec<Board> = fens.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let mut f = forest(4, 40, 4);
        f.set_start_fens(&fens.map(String::from)).unwrap();
        let mut seen = 0;
        while !f.is_done() {
            for slot in &f.slots {
                if slot.game.ply() == 0 {
                    let h = slot.game.board.zobrist_hash();
                    assert!(
                        starts.iter().any(|b| b.zobrist_hash() == h),
                        "begona boshlanish"
                    );
                    seen += 1;
                }
            }
            wave(&mut f);
        }
        assert!(seen >= 4, "boshlanishlar tekshirilmadi");
        assert!(
            f.set_start_fens(&[]).is_err(),
            "bo'sh ro'yxat qabul qilindi"
        );
        assert!(
            f.set_start_fens(&["yaroqsiz".into()]).is_err(),
            "buzuq FEN qabul qilindi"
        );
    }

    #[test]
    fn endless_forest_keeps_every_slot_busy() {
        let mut f = forest(6, u32::MAX, 8);
        let mut waves = 0;
        while f.finished_games() < 12 {
            wave(&mut f);
            assert_eq!(f.slots.len(), 6, "o'yin o'rni bo'shab qoldi");
            waves += 1;
            assert!(waves < 2_000_000, "o'yinlar tugamadi");
        }
        assert!(!f.is_done());
        let records = f.take_records();
        assert!(!records.is_empty());
        assert!(records.iter().all(|r| (0..=2).contains(&r.z)));
        assert!(f.take_records().is_empty());
    }

    #[test]
    fn new_sims_apply_only_to_searches_that_start_later() {
        let mut f = forest(4, 4, 16);
        wave(&mut f);
        f.set_sims(64);
        assert!(
            f.slots.iter().all(|s| s.target_sims == 16),
            "boshlangan qidiruv byudjeti o'zgardi"
        );
        let fresh = SelfPlayForest::new_slot(&mut f.rng, 0, &Starts::Random, 0.0);
        assert_eq!(fresh.target_sims, 0, "yangi o'yin joriy sims ni oladi");
        assert_eq!(f.sims, 64);
    }

    #[test]
    fn changing_sims_mid_game_keeps_targets_valid() {
        let mut f = forest(4, 8, 16);
        for (i, sims) in [32, 4, 24, 1].into_iter().cycle().enumerate() {
            if f.is_done() {
                break;
            }
            for _ in 0..7 {
                wave(&mut f);
            }
            f.set_sims(sims);
            assert!(i < 1_000_000, "o'yinlar tugamadi");
        }
        assert_eq!(f.white_wins + f.black_wins + f.draws, 8);
        for r in &f.take_records() {
            let s: f32 = r.pi.iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "{s}");
        }
        assert_eq!(f.check_integrity().1, 0);
    }
}
