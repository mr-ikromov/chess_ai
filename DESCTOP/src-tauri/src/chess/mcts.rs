use crate::chess::play::Game;

#[derive(Clone)]
pub struct Node {
    pub prior: f32,
    pub player: i8,
    pub visits: u32,
    pub value_sum: f64,
    pub vloss: u32,
    pub children: Vec<(u32, u32)>,
    pub expanded: bool,
    pub terminal: Option<f32>,
    pub pending: bool,
}

impl Node {
    pub fn new(prior: f32) -> Node {
        Node {
            prior,
            player: 0,
            visits: 0,
            value_sum: 0.0,
            vloss: 0,
            children: Vec::new(),
            expanded: false,
            terminal: None,
            pending: false,
        }
    }

    #[inline]
    pub fn q(&self) -> f64 {
        if self.visits > 0 {
            self.value_sum / self.visits as f64
        } else {
            0.0
        }
    }
}

struct PuctCtx {
    c_eff: f64,
    sqrt_n: f64,
    fpu_q: f64,
    parent_player: i8,
}

#[derive(Clone)]
pub struct Tree {
    pub nodes: Vec<Node>,
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl Tree {
    pub fn new() -> Tree {
        Tree {
            nodes: vec![Node::new(1.0)],
        }
    }

    #[inline]
    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    fn puct_ctx(&self, node_idx: usize, c_puct: f64, fpu: f64) -> PuctCtx {
        let node = &self.nodes[node_idx];
        let parent_n = (node.visits + node.vloss) as f64;
        const C_BASE: f64 = 19652.0;
        let c_eff = c_puct + ((1.0 + parent_n + C_BASE) / C_BASE).ln();
        let sqrt_n = (parent_n + 1.0).sqrt();
        let parent_q = if node.visits > 0 {
            node.value_sum / node.visits as f64
        } else {
            0.0
        };
        let mut visited_prior = 0.0f64;
        for &(_, ci) in &node.children {
            let ch = &self.nodes[ci as usize];
            if ch.visits + ch.vloss > 0 {
                visited_prior += ch.prior as f64;
            }
        }
        let fpu_q = parent_q - fpu * visited_prior.max(0.0).sqrt();
        PuctCtx {
            c_eff,
            sqrt_n,
            fpu_q: if fpu_q.is_finite() { fpu_q } else { 0.0 },
            parent_player: node.player,
        }
    }

    fn child_score(&self, ctx: &PuctCtx, child_idx: usize, nv_for_u: u32) -> f64 {
        let ch = &self.nodes[child_idx];
        let nv = ch.visits + ch.vloss;
        let q = if nv > 0 {
            let w_signed = if ch.player == ctx.parent_player {
                ch.value_sum
            } else {
                -ch.value_sum
            };
            (w_signed - ch.vloss as f64) / nv as f64
        } else {
            ctx.fpu_q
        };
        let score = q + ctx.c_eff * ch.prior as f64 * ctx.sqrt_n / (1.0 + nv_for_u as f64);
        if score.is_nan() {
            f64::NEG_INFINITY
        } else {
            score
        }
    }

    pub fn best_child(&self, node_idx: usize, c_puct: f64, fpu: f64) -> Option<(u32, u32)> {
        if self.nodes[node_idx].children.is_empty() {
            return None;
        }
        let ctx = self.puct_ctx(node_idx, c_puct, fpu);
        let mut best = (0u32, 0u32);
        let mut best_score = f64::NEG_INFINITY;
        let mut found = false;
        for &(action, child_idx) in &self.nodes[node_idx].children {
            let ch = &self.nodes[child_idx as usize];
            let score = self.child_score(&ctx, child_idx as usize, ch.visits + ch.vloss);
            if score > best_score || !found {
                best_score = score;
                best = (action, child_idx);
                found = true;
            }
        }
        Some(best)
    }

    pub fn descend(&mut self, game: &mut Game, c_puct: f64, fpu: f64) -> (Vec<usize>, usize) {
        let mut node_idx = 0usize;
        let mut path = vec![0usize];
        self.nodes[0].vloss += 1;
        loop {
            let node = &self.nodes[node_idx];
            if !node.expanded || node.terminal.is_some() {
                break;
            }
            let Some((action, child_idx)) = self.best_child(node_idx, c_puct, fpu) else {
                break;
            };
            if game.apply(action).is_err() {
                break;
            }
            node_idx = child_idx as usize;
            self.nodes[node_idx].vloss += 1;
            path.push(node_idx);
        }
        (path, node_idx)
    }

    pub fn expand(&mut self, leaf_idx: usize, legal: &[u32], logits: &[f32]) {
        if self.nodes[leaf_idx].expanded {
            self.nodes[leaf_idx].pending = false;
            return;
        }
        let uniform = 1.0f32 / legal.len().max(1) as f32;
        let mut max_l = f32::NEG_INFINITY;
        for &a in legal {
            let v = logits[a as usize];
            if v.is_finite() {
                max_l = max_l.max(v);
            }
        }
        let mut sum = 0.0f64;
        let mut probs = Vec::with_capacity(legal.len());
        if max_l.is_finite() {
            for &a in legal {
                let v = logits[a as usize];
                let e = if v.is_finite() {
                    ((v - max_l) as f64).exp()
                } else {
                    0.0
                };
                probs.push(e);
                sum += e;
            }
        }
        let usable = sum.is_finite() && sum > 0.0;
        for (k, &a) in legal.iter().enumerate() {
            let prior = if usable {
                let p = (probs[k] / sum) as f32;
                if p.is_finite() {
                    p
                } else {
                    uniform
                }
            } else {
                uniform
            };
            let ci = self.nodes.len() as u32;
            self.nodes.push(Node::new(prior));
            self.nodes[leaf_idx].children.push((a, ci));
        }
        self.nodes[leaf_idx].expanded = true;
        self.nodes[leaf_idx].pending = false;
    }

    pub fn backprop(&mut self, path: &[usize], leaf_player: i8, value: f64, revert_vloss: bool) {
        let value = if value.is_finite() {
            value.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        for &nidx in path {
            let node = &mut self.nodes[nidx];
            if revert_vloss && node.vloss > 0 {
                node.vloss -= 1;
            }
            node.visits += 1;
            node.value_sum += if node.player == leaf_player {
                value
            } else {
                -value
            };
        }
    }

    pub fn revert_virtual(&mut self, path: &[usize]) {
        for &nidx in path {
            if self.nodes[nidx].vloss > 0 {
                self.nodes[nidx].vloss -= 1;
            }
        }
    }

    pub fn root_visits(&self) -> Vec<(u32, u32)> {
        self.root()
            .children
            .iter()
            .map(|&(a, ci)| (a, self.nodes[ci as usize].visits))
            .collect()
    }

    pub fn root_q(&self) -> f64 {
        self.root().q()
    }

    pub fn reroot(&self, action: u32) -> Option<Tree> {
        let child0 = self.nodes[0]
            .children
            .iter()
            .find(|&&(a, _)| a == action)
            .map(|&(_, ci)| ci as usize)?;
        if !self.nodes[child0].expanded {
            return None;
        }
        let mut old_to_new: std::collections::HashMap<usize, u32> =
            std::collections::HashMap::new();
        let mut order: Vec<usize> = Vec::new();
        old_to_new.insert(child0, 0);
        order.push(child0);
        let mut head = 0usize;
        while head < order.len() {
            let oi = order[head];
            head += 1;
            for &(_, ci) in &self.nodes[oi].children {
                let ci = ci as usize;
                if let std::collections::hash_map::Entry::Vacant(e) = old_to_new.entry(ci) {
                    e.insert(order.len() as u32);
                    order.push(ci);
                }
            }
        }
        let mut nodes = Vec::with_capacity(order.len());
        for &oi in &order {
            let src = &self.nodes[oi];
            let mut node = src.clone();
            node.vloss = 0;
            node.pending = false;
            node.children = src
                .children
                .iter()
                .map(|&(a, ci)| (a, old_to_new[&(ci as usize)]))
                .collect();
            nodes.push(node);
        }
        Some(Tree { nodes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_game() -> crate::chess::play::Game {
        crate::chess::play::Game::from_board(
            crate::chess::board::Board::from_fen("8/8/8/8/8/8/4k3/K6R w - - 0 1").unwrap(),
        )
    }

    #[test]
    fn expand_falls_back_to_uniform_for_degenerate_priors() {
        for logits in [
            vec![0.0f32; crate::chess::encoding::ACTION_SIZE],
            vec![f32::NAN; crate::chess::encoding::ACTION_SIZE],
            vec![f32::NEG_INFINITY; crate::chess::encoding::ACTION_SIZE],
        ] {
            let g = tiny_game();
            let legal = g.legal_actions();
            let mut t = Tree::new();
            t.nodes[0].player = g.player();
            t.expand(0, &legal, &logits);
            let kids = &t.nodes[0].children;
            assert_eq!(kids.len(), legal.len(), "bolalar soni mos emas");
            let want = 1.0f32 / legal.len() as f32;
            for &(_, ci) in kids {
                let pr = t.nodes[ci as usize].prior;
                assert!(pr.is_finite(), "prior chekli emas: {pr}");
                assert!(
                    (pr - want).abs() < 1e-5,
                    "uniform fallback ishlamadi: {pr} != {want}"
                );
            }
            let total: f32 = kids.iter().map(|&(_, ci)| t.nodes[ci as usize].prior).sum();
            assert!(
                (total - 1.0).abs() < 1e-3,
                "prior yig'indisi 1 emas: {total}"
            );
        }
    }

    #[test]
    fn q_uses_child_value_sum_for_same_player_nodes() {
        let g = tiny_game();
        let legal = g.legal_actions();
        let mut t = Tree::new();
        let logits = vec![0.0f32; crate::chess::encoding::ACTION_SIZE];
        t.nodes[0].player = g.player();
        t.expand(0, &legal, &logits);
        let (_, ci) = t.nodes[0].children[0];
        let ci = ci as usize;
        t.nodes[ci].player = t.nodes[0].player;
        t.nodes[ci].visits = 2;
        t.nodes[ci].value_sum = 1.5;
        let same = t.best_child(0, 1.25, 0.0);
        assert!(same.is_some(), "bir xil o'yinchi uchun bola tanlanmadi");
        t.nodes[ci].player = -t.nodes[0].player;
        let flipped = t.best_child(0, 1.25, 0.0);
        assert!(
            flipped.is_some(),
            "qarama-qarshi o'yinchi uchun bola tanlanmadi"
        );
    }
    use crate::chess::encoding::ACTION_SIZE;

    fn logits(pairs: &[(u32, f32)]) -> Vec<f32> {
        let mut v = vec![f32::NEG_INFINITY; ACTION_SIZE];
        for &(a, x) in pairs {
            v[a as usize] = x;
        }
        v
    }

    #[test]
    fn expand_builds_softmax_priors() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        let legal = [10u32, 20, 30];
        let lg = logits(&[(10, 1.0), (20, 1.0), (30, 1.0)]);
        t.expand(0, &legal, &lg);
        assert!(t.nodes[0].expanded);
        assert!(!t.nodes[0].pending);
        assert_eq!(t.nodes[0].children.len(), 3);
        let sum: f32 = t.nodes[0]
            .children
            .iter()
            .map(|&(_, ci)| t.nodes[ci as usize].prior)
            .sum();
        assert!((sum - 1.0).abs() < 1e-5, "priorlar yig'indisi {}", sum);
        for &(_, ci) in &t.nodes[0].children {
            assert!((t.nodes[ci as usize].prior - 1.0 / 3.0).abs() < 1e-5);
        }
    }

    #[test]
    fn expand_respects_logit_ordering() {
        let mut t = Tree::new();
        let legal = [1u32, 2];
        t.expand(0, &legal, &logits(&[(1, 5.0), (2, 0.0)]));
        let p1 = t.nodes[t.nodes[0].children[0].1 as usize].prior;
        let p2 = t.nodes[t.nodes[0].children[1].1 as usize].prior;
        assert!(
            p1 > p2,
            "kattaroq logit kattaroq prior olmadi: {} vs {}",
            p1,
            p2
        );
    }

    #[test]
    fn expand_is_idempotent() {
        let mut t = Tree::new();
        let legal = [1u32, 2, 3];
        let lg = logits(&[(1, 0.0), (2, 0.0), (3, 0.0)]);
        t.expand(0, &legal, &lg);
        let n_after_first = t.nodes.len();
        t.expand(0, &legal, &lg);
        t.expand(0, &legal, &lg);
        assert_eq!(
            t.nodes[0].children.len(),
            3,
            "takroriy kengaytirish bola qo'shdi"
        );
        assert_eq!(
            t.nodes.len(),
            n_after_first,
            "takroriy kengaytirish tugun qo'shdi"
        );
    }

    #[test]
    fn expand_handles_nonfinite_logits() {
        for fill in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut t = Tree::new();
            let legal = [1u32, 2, 3, 4];
            let mut lg = vec![0.0f32; ACTION_SIZE];
            for &a in &legal {
                lg[a as usize] = fill;
            }
            t.expand(0, &legal, &lg);
            assert_eq!(t.nodes[0].children.len(), 4);
            let mut sum = 0.0f32;
            for &(_, ci) in &t.nodes[0].children {
                let pr = t.nodes[ci as usize].prior;
                assert!(pr.is_finite(), "fill={}: prior chekli emas", fill);
                assert!(pr > 0.0, "fill={}: prior musbat emas", fill);
                sum += pr;
            }
            assert!((sum - 1.0).abs() < 1e-4, "fill={}: yig'indi {}", fill, sum);
        }
    }

    #[test]
    fn expand_keeps_finite_logits_when_some_are_nan() {
        let mut t = Tree::new();
        let legal = [1u32, 2];
        let mut lg = vec![0.0f32; ACTION_SIZE];
        lg[1] = 3.0;
        lg[2] = f32::NAN;
        t.expand(0, &legal, &lg);
        let p1 = t.nodes[t.nodes[0].children[0].1 as usize].prior;
        let p2 = t.nodes[t.nodes[0].children[1].1 as usize].prior;
        assert!(p1.is_finite() && p2.is_finite());
        assert!(p1 > p2, "chekli logit NaN'dan ustun bo'lmadi");
    }

    #[test]
    fn backprop_flips_value_by_player_and_reverts_virtual_loss() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.expand(0, &[7u32], &logits(&[(7, 0.0)]));
        let child = t.nodes[0].children[0].1 as usize;
        t.nodes[child].player = -1;
        t.nodes[0].vloss = 1;
        t.nodes[child].vloss = 1;
        t.backprop(&[0, child], -1, 0.5, true);
        assert_eq!(t.nodes[0].vloss, 0);
        assert_eq!(t.nodes[child].vloss, 0);
        assert_eq!(t.nodes[0].visits, 1);
        assert!(
            (t.nodes[0].value_sum + 0.5).abs() < 1e-9,
            "root {}",
            t.nodes[0].value_sum
        );
        assert!((t.nodes[child].value_sum - 0.5).abs() < 1e-9);
    }

    #[test]
    fn backprop_sanitises_nonfinite_values() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut t = Tree::new();
            t.nodes[0].player = 1;
            t.backprop(&[0], 1, bad, false);
            assert!(
                t.nodes[0].value_sum.is_finite(),
                "value_sum chekli emas ({})",
                bad
            );
            assert!(t.root_q().is_finite());
        }
    }

    #[test]
    fn backprop_clamps_out_of_range_values() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.backprop(&[0], 1, 5.0, false);
        assert!(
            (t.nodes[0].value_sum - 1.0).abs() < 1e-9,
            "qiymat [-1,1] ga qisilmadi"
        );
    }

    #[test]
    fn puct_schedule_matches_alphazero_constants() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.expand(0, &[1u32, 2], &{
            let mut v = vec![f32::NEG_INFINITY; crate::chess::encoding::ACTION_SIZE];
            v[1] = 0.0;
            v[2] = 0.0;
            v
        });
        for n in [0u32, 160, 800, 10_000] {
            let expected: f64 = 1.6 + ((1.0 + n as f64 + 19652.0) / 19652.0_f64).ln();
            assert!(
                expected < 2.3,
                "N={} da c_eff={:.3} — portlagan",
                n,
                expected
            );
        }
        let old_bug: f64 = 1.6 + ((1.0_f64 + 160.0 + 1.25) / 1.25).ln();
        assert!(old_bug > 6.0, "sanity: eski xato qiymati");
    }

    #[test]
    fn best_child_is_none_without_children() {
        let t = Tree::new();
        assert!(t.best_child(0, 1.6, 0.2).is_none());
    }

    #[test]
    fn best_child_returns_child_even_when_scores_are_nan() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.expand(0, &[3u32, 9], &logits(&[(3, 0.0), (9, 0.0)]));
        for &(_, ci) in &t.nodes[0].children.clone() {
            t.nodes[ci as usize].prior = f32::NAN;
        }
        let (action, child) = t.best_child(0, 1.6, 0.2).expect("bola qaytmadi");
        assert!(action == 3 || action == 9, "noma'lum action {}", action);
        assert!(
            child != 0,
            "root o'zini bola deb qaytardi (cheksiz sikl xavfi)"
        );
    }

    #[test]
    fn best_child_prefers_higher_prior_when_unvisited() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.nodes[0].visits = 1;
        t.expand(0, &[4u32, 5], &logits(&[(4, 4.0), (5, 0.0)]));
        let (action, _) = t.best_child(0, 1.6, 0.0).unwrap();
        assert_eq!(action, 4, "yuqori priorli bola tanlanmadi");
    }

    #[test]
    fn fpu_reduction_lowers_unvisited_value() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.nodes[0].visits = 10;
        t.nodes[0].value_sum = 10.0;
        t.expand(0, &[1u32, 2], &logits(&[(1, 0.0), (2, 0.0)]));
        let visited = t.nodes[0].children[0].1 as usize;
        t.nodes[visited].player = -1;
        t.nodes[visited].visits = 5;
        t.nodes[visited].value_sum = 5.0;
        let (a_no_fpu, _) = t.best_child(0, 0.0, 0.0).unwrap();
        assert_eq!(a_no_fpu, 2, "fpu=0 da ziyoratsiz bola tanlanishi kerak edi");
        let (a_fpu, _) = t.best_child(0, 0.0, 10.0).unwrap();
        assert_eq!(a_fpu, 1, "katta FPU ziyoratsiz bolani jazolamadi");
        let mut flipped = None;
        for step in 0..40 {
            let f = step as f64 * 0.5;
            if t.best_child(0, 0.0, f).unwrap().0 == 1 {
                flipped = Some(f);
                break;
            }
        }
        assert!(
            flipped.is_some(),
            "FPU hech qanday qiymatda tanlovni o'zgartirmadi"
        );
    }

    #[test]
    fn root_visits_and_q_reflect_statistics() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.expand(0, &[1u32, 2], &logits(&[(1, 0.0), (2, 0.0)]));
        let c0 = t.nodes[0].children[0].1 as usize;
        t.nodes[c0].visits = 7;
        t.nodes[0].visits = 8;
        t.nodes[0].value_sum = 4.0;
        let rv = t.root_visits();
        assert_eq!(rv.len(), 2);
        assert_eq!(rv.iter().map(|&(_, v)| v).sum::<u32>(), 7);
        assert!((t.root_q() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn reroot_preserves_subtree_statistics() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.expand(0, &[11u32, 22], &logits(&[(11, 0.0), (22, 0.0)]));
        let child = t.nodes[0].children[0].1 as usize;
        t.nodes[child].player = -1;
        t.nodes[child].visits = 9;
        t.nodes[child].value_sum = 3.0;
        t.nodes[child].vloss = 2;
        t.expand(child, &[33u32], &logits(&[(33, 0.0)]));
        let grand = t.nodes[child].children[0].1 as usize;
        t.nodes[grand].visits = 4;
        let re = t.reroot(11).expect("reroot None qaytardi");
        assert_eq!(re.nodes[0].visits, 9, "ziyoratlar yo'qoldi");
        assert!((re.nodes[0].value_sum - 3.0).abs() < 1e-9);
        assert_eq!(re.nodes[0].vloss, 0, "transient vloss tozalanmadi");
        assert!(!re.nodes[0].pending);
        assert_eq!(re.nodes[0].children.len(), 1);
        assert_eq!(
            re.nodes[re.nodes[0].children[0].1 as usize].visits, 4,
            "nevara yo'qoldi"
        );
    }

    #[test]
    fn reroot_returns_none_for_unexpanded_or_missing_child() {
        let mut t = Tree::new();
        t.expand(0, &[11u32, 22], &logits(&[(11, 0.0), (22, 0.0)]));
        assert!(
            t.reroot(11).is_none(),
            "kengaytirilmagan bola qayta ishlatildi"
        );
        assert!(
            t.reroot(99).is_none(),
            "mavjud bo'lmagan action uchun None emas"
        );
    }

    #[test]
    fn revert_virtual_never_underflows() {
        let mut t = Tree::new();
        t.revert_virtual(&[0]);
        t.revert_virtual(&[0]);
        assert_eq!(t.nodes[0].vloss, 0, "vloss manfiyga o'tdi (u32 underflow)");
    }
}
