use crate::chess::mcts::Tree;
use crate::chess::play::Game;
use crate::chess::board::Board;
use crate::chess::encoding::INPUT_SIZE;

struct Pending {
    path: Vec<usize>,
    leaf_idx: usize,
    game: Game,
    is_root: bool,
    legal: Vec<u32>,
}

pub struct Searcher {
    game: Game,
    tree: Tree,
    sims_done: u32,
    sims: u32,
    c_puct: f64,
    fpu: f64,
    leaves_per_wave: u32,
    pending: Vec<Pending>,
    root_done: bool,
    terminal: bool,
    last_fen: Option<String>,
    last_moves: Vec<String>,
}

impl Searcher {
    pub fn new(sims: u32, c_puct: f64, fpu: f64, leaves_per_wave: u32) -> Searcher {
        Searcher {
            game: Game::new(),
            tree: Tree::new(),
            sims_done: 0,
            sims,
            c_puct,
            fpu,
            leaves_per_wave: leaves_per_wave.max(1),
            pending: Vec::new(),
            root_done: false,
            terminal: false,
            last_fen: None,
            last_moves: Vec::new(),
        }
    }

    pub fn set_sims(&mut self, sims: u32) {
        self.sims = sims;
    }

    pub fn set_position(&mut self, fen: Option<&str>, moves: &[String]) -> Result<(), String> {
        let board = match fen {
            Some(f) => Board::from_fen(f)?,
            None => Board::startpos(),
        };
        let mut game = Game::from_board(board);
        let mut actions = Vec::with_capacity(moves.len());
        for m in moves {
            let action =
                Self::uci_to_action(&game, m).ok_or_else(|| format!("yurish legal emas: {}", m))?;
            game.apply(action)?;
            actions.push(action);
        }
        let same_start = self.last_fen.as_deref() == fen;
        if same_start && self.root_done && moves == self.last_moves {
            self.game = game;
            self.pending.clear();
            self.sims_done = 0;
            self.terminal = self.outcome().is_some();
            return Ok(());
        }
        let extends = same_start
            && moves.len() > self.last_moves.len()
            && moves.starts_with(&self.last_moves);
        let reused = if extends && self.root_done {
            let mut tree = Some(std::mem::take(&mut self.tree));
            for &action in &actions[self.last_moves.len()..] {
                tree = tree.and_then(|t| t.reroot(action));
                if tree.is_none() {
                    break;
                }
            }
            tree
        } else {
            None
        };
        self.game = game;
        self.last_fen = fen.map(|f| f.to_string());
        self.last_moves = moves.to_vec();
        self.pending.clear();
        self.sims_done = 0;
        self.terminal = self.outcome().is_some();
        match reused {
            Some(t) => {
                self.tree = t;
                self.root_done = true;
            }
            None => {
                self.tree = Tree::new();
                self.root_done = false;
            }
        }
        Ok(())
    }

    pub fn new_game(&mut self) {
        self.tree = Tree::new();
        self.sims_done = 0;
        self.pending.clear();
        self.root_done = false;
        self.last_fen = None;
        self.last_moves.clear();
    }

    fn uci_to_action(game: &Game, uci: &str) -> Option<u32> {
        let flip = game.board.turn == crate::chess::types::Color::Black;
        game.board
            .legal_moves()
            .into_iter()
            .find(|mv| mv.to_uci() == uci)
            .map(|mv| crate::chess::encoding::move_to_action(&mv, flip) as u32)
    }

    fn outcome(&self) -> Option<i8> {
        self.game.winner()
    }

    pub fn is_done(&self) -> bool {
        self.terminal || (self.root_done && self.sims_done >= self.sims)
    }

    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn collect(&mut self) -> Vec<f32> {
        self.pending.clear();
        if self.is_done() {
            return Vec::new();
        }
        if !self.root_done {
            let game = self.game.clone();
            self.add_leaf(vec![0], 0, game, true);
        } else {
            let n = self.leaves_per_wave.min(self.sims - self.sims_done);
            for _ in 0..n {
                let mut game = self.game.clone();
                let (path, leaf_idx) = self.tree.descend(&mut game, self.c_puct, self.fpu);
                let leaf = &self.tree.nodes[leaf_idx];
                if let Some(tv) = leaf.terminal {
                    let lp = leaf.player;
                    self.tree.backprop(&path, lp, tv as f64, true);
                    self.sims_done += 1;
                    continue;
                }
                if leaf.pending {
                    self.tree.revert_virtual(&path);
                    continue;
                }
                self.add_leaf(path, leaf_idx, game, false);
            }
        }
        let mut out = Vec::with_capacity(self.pending.len() * INPUT_SIZE);
        for p in &self.pending {
            out.extend_from_slice(&p.game.encode());
        }
        out
    }

    fn add_leaf(&mut self, path: Vec<usize>, leaf_idx: usize, game: Game, is_root: bool) {
        if let Some(w) = game.winner() {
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
                self.terminal = true;
            } else {
                self.sims_done += 1;
            }
            return;
        }
        if self.tree.nodes[leaf_idx].expanded {
            self.tree.revert_virtual(&path);
            self.sims_done += 1;
            return;
        }
        let player = game.player();
        self.tree.nodes[leaf_idx].player = player;
        self.tree.nodes[leaf_idx].pending = true;
        let legal = game.legal_actions();
        self.pending.push(Pending {
            path,
            leaf_idx,
            game,
            is_root,
            legal,
        });
    }

    pub fn apply(&mut self, logits: &[f32], values: &[f32]) {
        let pend = std::mem::take(&mut self.pending);
        for (i, p) in pend.iter().enumerate() {
            let off = i * crate::chess::encoding::ACTION_SIZE;
            let lg = &logits[off..off + crate::chess::encoding::ACTION_SIZE];
            let leaf_player = self.tree.nodes[p.leaf_idx].player;
            self.tree.expand(p.leaf_idx, &p.legal, lg);
            if p.is_root {
                self.root_done = true;
                self.tree
                    .backprop(&p.path, leaf_player, values[i] as f64, false);
            } else {
                self.tree
                    .backprop(&p.path, leaf_player, values[i] as f64, true);
                self.sims_done += 1;
            }
        }
    }

    pub fn root_visits(&self) -> Vec<(u32, u32)> {
        self.tree.root_visits()
    }

    pub fn root_q(&self) -> f64 {
        self.tree.root_q()
    }

    pub fn best_move(&self) -> Option<String> {
        let root = self.tree.root();
        let &(best_a, _) = root.children.iter().max_by(|&&(_, a), &&(_, b)| {
            let (a, b) = (&self.tree.nodes[a as usize], &self.tree.nodes[b as usize]);
            a.visits.cmp(&b.visits).then(a.prior.total_cmp(&b.prior))
        })?;
        let mv = self.game.board.action_to_move(best_a)?;
        Some(mv.to_uci())
    }

    #[cfg(test)]
    pub fn check_integrity(&self) -> (u64, u64) {
        let n = self.tree.nodes.len();
        let mut checked = 0u64;
        let mut errors = 0u64;
        for node in &self.tree.nodes {
            checked += 1;
            let mut seen = std::collections::HashSet::new();
            for &(action, ci) in &node.children {
                if !seen.insert(action) {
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
        (checked, errors)
    }

    #[cfg(test)]
    pub fn fen(&self) -> String {
        self.game.board.to_fen()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(searcher: &mut Searcher) {
        let mut guard = 0;
        while !searcher.is_done() {
            let x = searcher.collect();
            let m = x.len() / INPUT_SIZE;
            if m == 0 {
                guard += 1;
                assert!(guard < 10_000, "cheksiz sikl");
                continue;
            }
            let logits = vec![0.0f32; m * crate::chess::encoding::ACTION_SIZE];
            let values = vec![0.0f32; m];
            searcher.apply(&logits, &values);
            guard += 1;
            assert!(guard < 10_000, "cheksiz sikl");
        }
    }

    #[test]
    fn tied_visits_pick_the_move_the_network_prefers() {
        let root_legal = Game::new().legal_actions();
        let picks = [
            root_legal[0],
            root_legal[root_legal.len() / 2],
            root_legal[root_legal.len() - 1],
        ];
        for order in [[3.0f32, 2.9, 2.8], [2.8, 2.9, 3.0]] {
            let mut s = Searcher::new(4, 1.6, 0.2, 4);
            s.set_position(None, &[]).unwrap();
            while !s.is_done() {
                let x = s.collect();
                let m = x.len() / INPUT_SIZE;
                let size = crate::chess::encoding::ACTION_SIZE;
                let mut logits = vec![0.0f32; m * size];
                for row in 0..m {
                    for (k, &a) in picks.iter().enumerate() {
                        logits[row * size + a as usize] = order[k];
                    }
                }
                s.apply(&logits, &vec![0.0f32; m]);
            }
            let visits = s.root_visits();
            let top = visits.iter().map(|&(_, v)| v).max().unwrap();
            let tied = visits.iter().filter(|&&(_, v)| v == top).count();
            assert!(tied > 1, "sinov tenglik yaratmadi: {visits:?}");
            let k = if order[0] > order[2] { 0 } else { 2 };
            let want = s.game.board.action_to_move(picks[k]).unwrap().to_uci();
            assert_eq!(
                s.best_move().unwrap(),
                want,
                "tartib {order:?}, teng {tied}"
            );
        }
    }

    #[test]
    fn duplicate_pending_leaf_in_one_wave_is_reverted() {
        let mut s = Searcher::new(16, 1.6, 0.2, 4);
        s.set_position(Some("k7/1P6/K7/8/8/8/8/8 b - - 0 1"), &[])
            .unwrap();
        assert_eq!(
            s.game.board.legal_moves().len(),
            1,
            "pozitsiya majburiy emas"
        );
        run(&mut s);
        assert_eq!(
            s.best_move().as_deref(),
            Some("a8b8"),
            "majburiy yurish topilmadi"
        );
        let (checked, errors) = s.check_integrity();
        assert!(checked > 0 && errors == 0, "daraxt buzildi: {errors}");
    }

    #[test]
    fn finds_mate_in_one() {
        let mut s = Searcher::new(400, 1.6, 0.2, 4);
        s.set_position(Some("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"), &[])
            .unwrap();
        run(&mut s);
        assert_eq!(s.best_move().as_deref(), Some("a1a8"), "mat-1 topilmadi");
        assert!(s.root_q() > 0.0, "yutadigan pozitsiyada root_q <= 0");
    }

    #[test]
    fn terminal_position_is_done_immediately() {
        let mut s = Searcher::new(100, 1.6, 0.2, 4);
        s.set_position(Some("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1"), &[])
            .unwrap();
        assert!(s.is_done());
        assert!(s.best_move().is_none());
    }

    #[test]
    fn position_with_moves_tracks_history() {
        let mut s = Searcher::new(50, 1.6, 0.2, 4);
        let moves: Vec<String> = ["e2e4", "e7e5", "g1f3"]
            .iter()
            .map(|x| x.to_string())
            .collect();
        s.set_position(None, &moves).unwrap();
        assert!(s
            .fen()
            .starts_with("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b"));
        run(&mut s);
        assert!(s.best_move().is_some());
    }

    #[test]
    fn tree_is_reused_when_position_extends() {
        let mut s = Searcher::new(60, 1.6, 0.2, 4);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        let root_visits_before: u32 = s.root_visits().iter().map(|&(_, v)| v).sum();
        assert!(root_visits_before > 0);
        let played = s.best_move().unwrap();
        s.set_position(None, std::slice::from_ref(&played)).unwrap();
        let carried: u32 = s.root_visits().iter().map(|&(_, v)| v).sum();
        assert!(
            carried > 0,
            "daraxt qayta ishlatilmadi (ziyoratlar yo'qoldi)"
        );
        run(&mut s);
        assert!(s.best_move().is_some());
    }

    #[test]
    fn tree_is_rebuilt_on_unrelated_position() {
        let mut s = Searcher::new(40, 1.6, 0.2, 4);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        s.set_position(Some("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"), &[])
            .unwrap();
        let carried: u32 = s.root_visits().iter().map(|&(_, v)| v).sum();
        assert_eq!(carried, 0, "aloqasiz pozitsiyada eski daraxt ishlatildi");
        run(&mut s);
        assert_eq!(s.best_move().as_deref(), Some("a1a8"));
    }

    #[test]
    fn new_game_clears_tree() {
        let mut s = Searcher::new(40, 1.6, 0.2, 4);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        let mv = s.best_move().unwrap();
        s.new_game();
        s.set_position(None, &[mv]).unwrap();
        let carried: u32 = s.root_visits().iter().map(|&(_, v)| v).sum();
        assert_eq!(carried, 0, "ucinewgame'dan keyin daraxt tozalanmadi");
    }

    #[test]
    fn failed_set_position_keeps_state() {
        let mut s = Searcher::new(40, 1.6, 0.2, 4);
        s.set_position(None, &["e2e4".to_string()]).unwrap();
        let before = s.fen();
        assert!(s
            .set_position(None, &["e2e4".to_string(), "zzzz".to_string()])
            .is_err());
        assert_eq!(s.fen(), before, "xato set_position holatni buzdi");
    }

    #[test]
    fn set_sims_changes_search_budget() {
        let mut s = Searcher::new(10, 1.6, 0.2, 1);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        let first = s.root_visits().iter().map(|&(_, v)| v).sum::<u32>();
        s.set_sims(40);
        run(&mut s);
        let second = s.root_visits().iter().map(|&(_, v)| v).sum::<u32>();
        assert!(
            second > first,
            "set_sims byudjetni oshirmadi: {} -> {}",
            first,
            second
        );
    }

    #[test]
    fn collect_is_empty_once_search_is_done() {
        let mut s = Searcher::new(8, 1.6, 0.2, 1);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        assert!(s.is_done());
        assert!(
            s.collect().is_empty(),
            "tugagan qidiruv hali barg qaytaryapti"
        );
        assert_eq!(s.pending_len(), 0);
    }

    #[test]
    fn pending_len_tracks_collected_leaves() {
        let mut s = Searcher::new(40, 1.6, 0.2, 4);
        s.set_position(None, &[]).unwrap();
        let x = s.collect();
        assert_eq!(s.pending_len(), x.len() / INPUT_SIZE);
        assert_eq!(s.pending_len(), 1, "root bitta barg bo'lishi kerak");
        s.apply(&vec![0.0f32; crate::chess::encoding::ACTION_SIZE], &[0.0]);
        let x2 = s.collect();
        assert_eq!(s.pending_len(), x2.len() / INPUT_SIZE);
        assert!(
            s.pending_len() > 1,
            "keyingi to'lqin bir nechta barg yig'ishi kerak"
        );
    }

    #[test]
    fn integrity_is_clean_after_full_search() {
        let mut s = Searcher::new(120, 1.6, 0.2, 4);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        let (checked, errors) = s.check_integrity();
        assert!(checked > 20, "juda kam tugun tekshirildi: {}", checked);
        assert_eq!(errors, 0);
    }

    #[test]
    fn integrity_detects_duplicate_children() {
        let mut s = Searcher::new(20, 1.6, 0.2, 1);
        s.set_position(None, &[]).unwrap();
        run(&mut s);
        let (_, before) = s.check_integrity();
        assert_eq!(before, 0);
        let dup = s.tree.nodes[0].children[0];
        s.tree.nodes[0].children.push(dup);
        let (_, after) = s.check_integrity();
        assert!(after > 0, "takroriy bola aniqlanmadi");
    }

    #[test]
    fn illegal_move_is_rejected() {
        let mut s = Searcher::new(10, 1.6, 0.2, 4);
        let moves: Vec<String> = vec!["e2e5".to_string()];
        assert!(s.set_position(None, &moves).is_err());
    }
}
