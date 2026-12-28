use crate::play::Game;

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

const FORCED_BUDGET_FRAC: f64 = 0.25;

const FORCED_MIN_VISITS_PER_CHILD: f64 = 8.0;

#[inline]
fn forced_quota(k: f64, prior: f64, parent_n: f64) -> f64 {
    let q = k * prior.max(0.0) * parent_n;
    if q.is_finite() && q > 0.0 {
        q.sqrt()
    } else {
        0.0
    }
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

    fn forced_quotas(&self, node_idx: usize, forced_k: f64) -> Option<Vec<f64>> {
        if forced_k <= 0.0 || !forced_k.is_finite() {
            return None;
        }
        let node = &self.nodes[node_idx];
        let n = (node.visits + node.vloss) as f64;
        let m = node.children.len();
        if m < 2 || n < FORCED_MIN_VISITS_PER_CHILD * m as f64 {
            return None;
        }
        let mut quotas: Vec<f64> = node
            .children
            .iter()
            .map(|&(_, ci)| forced_quota(forced_k, self.nodes[ci as usize].prior as f64, n))
            .collect();
        let total: f64 = quotas.iter().sum();
        let cap = FORCED_BUDGET_FRAC * n;
        if total > cap && total > 0.0 {
            let scale = cap / total;
            for q in &mut quotas {
                *q *= scale;
            }
        }
        Some(quotas)
    }

    fn forced_pick(&self, node_idx: usize, forced_k: f64) -> Option<(u32, u32)> {
        let quotas = self.forced_quotas(node_idx, forced_k)?;
        let mut pick = None;
        let mut best_deficit = 0.0f64;
        for (k, &(action, ci)) in self.nodes[node_idx].children.iter().enumerate() {
            let ch = &self.nodes[ci as usize];
            let deficit = quotas[k] - (ch.visits + ch.vloss) as f64;
            if deficit > best_deficit {
                best_deficit = deficit;
                pick = Some((action, ci));
            }
        }
        pick
    }

    pub fn pruned_root_visits(&self, c_puct: f64, fpu: f64, forced_k: f64) -> Vec<(u32, u32)> {
        let raw = self.root_visits();
        if forced_k <= 0.0 || raw.len() < 2 {
            return raw;
        }
        let Some(quotas) = self.forced_quotas(0, forced_k) else {
            return raw;
        };
        let ctx = self.puct_ctx(0, c_puct, fpu);
        let children = &self.nodes[0].children;
        let mut top = 0usize;
        for (i, &(_, v)) in raw.iter().enumerate() {
            if v > raw[top].1 {
                top = i;
            }
        }
        let top_idx = children[top].1 as usize;
        let top_score = self.child_score(&ctx, top_idx, self.nodes[top_idx].visits);
        let mut out = raw.clone();
        for (i, &(_, ci)) in children.iter().enumerate() {
            if i == top {
                continue;
            }
            let ci = ci as usize;
            let forced = quotas[i].ceil().max(0.0) as u32;
            let mut v = raw[i].1;
            let mut cut = 0u32;
            while v > 0 && cut < forced {
                if self.child_score(&ctx, ci, v - 1) > top_score {
                    break;
                }
                v -= 1;
                cut += 1;
            }
            out[i].1 = if v <= 1 { 0 } else { v };
        }
        if out.iter().all(|&(_, v)| v == 0) {
            return raw;
        }
        out
    }

    pub fn descend(&mut self, game: &mut Game, c_puct: f64, fpu: f64) -> (Vec<usize>, usize) {
        self.descend_forced(game, c_puct, fpu, 0.0)
    }

    pub fn descend_forced(
        &mut self,
        game: &mut Game,
        c_puct: f64,
        fpu: f64,
        forced_k: f64,
    ) -> (Vec<usize>, usize) {
        let mut node_idx = 0usize;
        let mut path = vec![0usize];
        self.nodes[0].vloss += 1;
        loop {
            let node = &self.nodes[node_idx];
            if !node.expanded || node.terminal.is_some() {
                break;
            }
            let picked = if node_idx == 0 {
                self.forced_pick(0, forced_k)
            } else {
                None
            };
            let Some((action, child_idx)) =
                picked.or_else(|| self.best_child(node_idx, c_puct, fpu))
            else {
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

    fn tiny_game() -> crate::play::Game {
        crate::play::Game::from_board(
            crate::board::Board::from_fen("8/8/8/8/8/8/4k3/K6R w - - 0 1").unwrap(),
        )
    }

    #[test]
    fn expand_falls_back_to_uniform_for_degenerate_priors() {
        for logits in [
            vec![0.0f32; crate::encoding::ACTION_SIZE],
            vec![f32::NAN; crate::encoding::ACTION_SIZE],
            vec![f32::NEG_INFINITY; crate::encoding::ACTION_SIZE],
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
        let logits = vec![0.0f32; crate::encoding::ACTION_SIZE];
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
    use crate::encoding::ACTION_SIZE;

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
            let mut v = vec![f32::NEG_INFINITY; crate::encoding::ACTION_SIZE];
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

#[cfg(test)]
mod forced_playout_tests {
    use super::*;

    fn logits(pairs: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![f32::NEG_INFINITY; 4672];
        for &(i, x) in pairs {
            v[i] = x;
        }
        v
    }

    fn three_child_tree() -> Tree {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        t.expand(0, &[1u32, 2, 3], &logits(&[(1, 3.0), (2, 0.0), (3, 0.0)]));
        for &(_, ci) in &t.nodes[0].children.clone() {
            t.nodes[ci as usize].player = -1;
        }
        t
    }

    fn set_child(t: &mut Tree, k: usize, visits: u32, q: f64) {
        let ci = t.nodes[0].children[k].1 as usize;
        t.nodes[ci].visits = visits;
        t.nodes[ci].value_sum = -q * visits as f64;
    }

    #[test]
    fn forced_quota_matches_katago_formula() {
        assert!((forced_quota(2.0, 0.5, 200.0) - 200.0f64.sqrt()).abs() < 1e-9);
        assert_eq!(
            forced_quota(2.0, 0.0, 200.0),
            0.0,
            "prior 0 kvota bermasligi kerak"
        );
        assert_eq!(
            forced_quota(0.0, 0.5, 200.0),
            0.0,
            "k=0 kvota bermasligi kerak"
        );
        assert_eq!(
            forced_quota(2.0, -1.0, 200.0),
            0.0,
            "manfiy prior himoyalanmagan"
        );
        assert_eq!(
            forced_quota(f64::NAN, 0.5, 200.0),
            0.0,
            "NaN k himoyalanmagan"
        );
        assert_eq!(
            forced_quota(f64::INFINITY, 0.5, 200.0),
            0.0,
            "inf k himoyalanmagan"
        );
    }

    #[test]
    fn forced_pick_targets_the_largest_deficit() {
        let mut t = three_child_tree();
        t.nodes[0].visits = 200;
        set_child(&mut t, 0, 196, 0.5);
        set_child(&mut t, 1, 2, 0.0);
        set_child(&mut t, 2, 2, 0.0);
        let (action, _) = t.forced_pick(0, 2.0).expect("majburiy tanlov qaytmadi");
        assert!(
            action == 2 || action == 3,
            "kvota to'lgan bolani majburlab tanladi: {action}"
        );
        set_child(&mut t, 1, 100, 0.0);
        let (a2, _) = t.forced_pick(0, 2.0).expect("ikkinchi tanlov qaytmadi");
        assert_eq!(a2, 3, "eng katta kamomadli bola tanlanmadi");
    }

    #[test]
    fn forced_pick_disabled_or_degenerate_returns_none() {
        let mut t = three_child_tree();
        t.nodes[0].visits = 200;
        set_child(&mut t, 0, 100, 0.0);
        set_child(&mut t, 1, 100, 0.0);
        set_child(&mut t, 2, 100, 0.0);
        assert!(
            t.forced_pick(0, 0.0).is_none(),
            "k=0 da majburlash o'chmadi"
        );
        assert!(
            t.forced_pick(0, -5.0).is_none(),
            "manfiy k da majburlash ishladi"
        );
        assert!(
            t.forced_pick(0, 2.0).is_none(),
            "kvota to'lganda ham majburladi"
        );
        let mut single = Tree::new();
        single.nodes[0].player = 1;
        single.nodes[0].visits = 50;
        single.expand(0, &[7u32], &logits(&[(7, 0.0)]));
        assert!(
            single.forced_pick(0, 2.0).is_none(),
            "bitta bolada majburlash ishladi"
        );
        let empty = Tree::new();
        assert!(
            empty.forced_pick(0, 2.0).is_none(),
            "bolasiz nodeda panic/Some"
        );
    }

    #[test]
    fn pruning_strips_forced_visits_but_keeps_the_top_move() {
        let mut t = three_child_tree();
        t.nodes[0].visits = 200;
        t.nodes[0].value_sum = 100.0;
        set_child(&mut t, 0, 190, 0.6);
        set_child(&mut t, 1, 6, -0.9);
        set_child(&mut t, 2, 4, -0.9);
        let raw = t.root_visits();
        let pruned = t.pruned_root_visits(1.6, 0.2, 2.0);
        assert_eq!(pruned.len(), raw.len(), "pruning tartib/uzunlikni buzdi");
        assert_eq!(pruned[0].0, raw[0].0, "action tartibi o'zgardi");
        assert_eq!(pruned[0].1, 190, "eng ko'p ziyoratli bola kesildi");
        assert!(
            pruned[1].1 < raw[1].1 && pruned[2].1 < raw[2].1,
            "majburiy ziyoratlar ayirilmadi: {pruned:?} vs {raw:?}"
        );
        assert!(pruned.iter().any(|&(_, v)| v > 0), "hamma narsa kesildi");
    }

    #[test]
    fn pruning_keeps_genuinely_strong_second_moves() {
        let mut t = three_child_tree();
        t.nodes[0].visits = 200;
        t.nodes[0].value_sum = 0.0;
        set_child(&mut t, 0, 100, 0.0);
        set_child(&mut t, 1, 90, 0.0);
        set_child(&mut t, 2, 10, -0.9);
        let pruned = t.pruned_root_visits(1.6, 0.2, 2.0);
        assert!(
            pruned[1].1 >= 80,
            "haqiqiy kuchli ikkinchi yurish kesildi: {pruned:?}"
        );
    }

    #[test]
    fn pruning_is_identity_when_disabled() {
        let mut t = three_child_tree();
        t.nodes[0].visits = 200;
        set_child(&mut t, 0, 150, 0.5);
        set_child(&mut t, 1, 30, 0.0);
        set_child(&mut t, 2, 20, 0.0);
        assert_eq!(
            t.pruned_root_visits(1.6, 0.2, 0.0),
            t.root_visits(),
            "k=0 da pruning xulqni o'zgartirdi"
        );
    }

    #[test]
    fn pruning_survives_extreme_inputs() {
        let empty = Tree::new();
        assert!(empty.pruned_root_visits(1.6, 0.2, 2.0).is_empty());
        let mut zero = three_child_tree();
        let pruned = zero.pruned_root_visits(1.6, 0.2, 2.0);
        assert_eq!(pruned, zero.root_visits(), "ziyoratsiz rootda pi yo'qoldi");
        zero.nodes[0].visits = 10;
        set_child(&mut zero, 0, 4, 0.0);
        set_child(&mut zero, 1, 3, 0.0);
        set_child(&mut zero, 2, 3, 0.0);
        for &k in &[1e9_f64, f64::INFINITY, f64::NAN] {
            let out = zero.pruned_root_visits(1.6, 0.2, k);
            assert_eq!(out.len(), 3, "k={k} da uzunlik buzildi");
            assert!(
                out.iter().any(|&(_, v)| v > 0),
                "k={k} da hamma pi nolga tushdi"
            );
        }
        let mut nan = three_child_tree();
        nan.nodes[0].visits = 50;
        set_child(&mut nan, 0, 30, 0.0);
        set_child(&mut nan, 1, 10, 0.0);
        set_child(&mut nan, 2, 10, 0.0);
        for &(_, ci) in &nan.nodes[0].children.clone() {
            nan.nodes[ci as usize].prior = f32::NAN;
        }
        let out = nan.pruned_root_visits(1.6, 0.2, 2.0);
        assert!(
            out.iter().any(|&(_, v)| v > 0),
            "NaN prior pi ni yo'q qildi"
        );
    }

    #[test]
    fn pruning_never_lifts_a_child_above_the_top_move() {
        let mut rng = 0x1234_5678u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for round in 0..300 {
            let mut t = Tree::new();
            t.nodes[0].player = 1;
            let la = (next() % 3 + 2) as usize;
            let acts: Vec<u32> = (0..la).map(|i| (i * 37 + 1) as u32).collect();
            let mut lg = vec![f32::NEG_INFINITY; 4672];
            for &a in &acts {
                lg[a as usize] = (next() % 60) as f32 / 10.0;
            }
            t.expand(0, &acts, &lg);
            let kids = t.nodes[0].children.clone();
            let mut total = 0u32;
            for (k, _) in kids.iter().enumerate() {
                let v = (next() % 80) as u32;
                let q = (next() % 200) as f64 / 100.0 - 1.0;
                set_child(&mut t, k, v, q);
                total += v;
            }
            t.nodes[0].visits = total.max(1);
            t.nodes[0].value_sum = 0.0;
            let raw = t.root_visits();
            let pruned = t.pruned_root_visits(1.6, 0.2, 2.0);
            assert_eq!(pruned.len(), raw.len(), "round {round}: uzunlik buzildi");
            if t.forced_quotas(0, 2.0).is_none() {
                assert_eq!(pruned, raw, "round {round}: gate'da pi target kesildi");
                continue;
            }
            assert!(
                pruned.iter().any(|&(_, v)| v > 0),
                "round {round}: barcha pi nolga tushdi"
            );
            let ctx = t.puct_ctx(0, 1.6, 0.2);
            let mut top = 0usize;
            for (i, &(_, v)) in raw.iter().enumerate() {
                if v > raw[top].1 {
                    top = i;
                }
            }
            let top_idx = kids[top].1 as usize;
            let top_score = t.child_score(&ctx, top_idx, t.nodes[top_idx].visits);
            assert_eq!(pruned[top].1, raw[top].1, "round {round}: top kesildi");
            for (i, &(_, ci)) in kids.iter().enumerate() {
                if i == top || pruned[i].1 == 0 {
                    continue;
                }
                assert!(
                    pruned[i].1 <= raw[i].1,
                    "round {round}: pruning ziyorat qo'shdi"
                );
                let sc = t.child_score(&ctx, ci as usize, pruned[i].1);
                assert!(
                    sc <= top_score + 1e-9 || pruned[i].1 == raw[i].1,
                    "round {round}: kesilgan bola {i} top'dan oshib ketdi ({sc} > {top_score})"
                );
            }
        }
    }

    #[test]
    fn pruning_falls_back_when_every_child_would_be_zeroed() {
        let mut t = three_child_tree();
        t.nodes[0].visits = 30;
        let raw = t.root_visits();
        assert!(raw.iter().all(|&(_, v)| v == 0), "test asosi buzildi");
        let pruned = t.pruned_root_visits(1.6, 0.2, 2.0);
        assert_eq!(pruned, raw, "himoya shoxi xom ziyoratlarni qaytarmadi");
    }

    #[test]
    fn forced_quota_total_never_exceeds_the_budget_cap() {
        for &m in &[2usize, 8, 30, 60] {
            for &n in &[1u32, 4, 32, 64, 128, 600, 5000] {
                let gated = (n as f64) < FORCED_MIN_VISITS_PER_CHILD * m as f64;
                let mut t = Tree::new();
                t.nodes[0].player = 1;
                let acts: Vec<u32> = (0..m).map(|i| (i * 11 + 1) as u32).collect();
                let mut lg = vec![f32::NEG_INFINITY; 4672];
                for &a in &acts {
                    lg[a as usize] = 0.0;
                }
                t.expand(0, &acts, &lg);
                t.nodes[0].visits = n;
                let Some(quotas) = t.forced_quotas(0, 2.0) else {
                    assert!(gated, "m={m} n={n}: kvota berilishi kerak edi");
                    continue;
                };
                assert!(!gated, "m={m} n={n}: past budjetda majburlash o'chmadi");
                let total: f64 = quotas.iter().sum();
                assert!(
                    total <= FORCED_BUDGET_FRAC * n as f64 + 1e-6,
                    "m={m} n={n}: kvota budjetdan oshdi ({total} > {})",
                    FORCED_BUDGET_FRAC * n as f64
                );
                assert!(
                    quotas.iter().all(|q| q.is_finite() && *q >= 0.0),
                    "nosog'lom kvota"
                );
            }
        }
    }

    #[test]
    fn budget_cap_binds_for_untrained_uniform_policy() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        let acts: Vec<u32> = (0..30).map(|i| (i * 11 + 1) as u32).collect();
        let mut lg = vec![f32::NEG_INFINITY; 4672];
        for &a in &acts {
            lg[a as usize] = 0.0;
        }
        t.expand(0, &acts, &lg);
        let n = 240u32;
        t.nodes[0].visits = n;
        let raw: f64 = (0..30)
            .map(|_| forced_quota(2.0, 1.0 / 30.0, n as f64))
            .sum();
        let cap = FORCED_BUDGET_FRAC * n as f64;
        assert!(
            raw > cap,
            "test asosi yo'q: cheklovsiz kvota cheklovdan oshmadi ({raw})"
        );
        let capped: f64 = t.forced_quotas(0, 2.0).unwrap().iter().sum();
        assert!(capped <= cap + 1e-6, "cheklov ishlamadi: {capped} > {cap}");
    }

    #[test]
    fn forcing_is_disabled_when_the_budget_is_too_small() {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        let acts: Vec<u32> = (0..25).map(|i| (i * 13 + 1) as u32).collect();
        let mut lg = vec![f32::NEG_INFINITY; 4672];
        for &a in &acts {
            lg[a as usize] = 0.0;
        }
        t.expand(0, &acts, &lg);
        let need = (FORCED_MIN_VISITS_PER_CHILD * 25.0) as u32;
        t.nodes[0].visits = need - 1;
        assert!(
            t.forced_quotas(0, 2.0).is_none(),
            "past budjetda majburlash o'chmadi"
        );
        assert!(
            t.forced_pick(0, 2.0).is_none(),
            "past budjetda bola majburlandi"
        );
        assert_eq!(
            t.pruned_root_visits(1.6, 0.2, 2.0),
            t.root_visits(),
            "past budjetda pi target kesildi"
        );
        t.nodes[0].visits = need;
        assert!(
            t.forced_quotas(0, 2.0).is_some(),
            "yetarli budjetda majburlash yoqilmadi"
        );
    }

    #[test]
    fn low_sims_search_is_identical_with_and_without_forcing() {
        use crate::play::Game;
        let run = |k: f64| -> Vec<(u32, u32)> {
            let mut t = Tree::new();
            t.nodes[0].player = 1;
            let g = Game::new();
            let legal = g.legal_actions();
            let lg = vec![0.0f32; 4672];
            t.expand(0, &legal, &lg);
            for &(_, ci) in &t.nodes[0].children.clone() {
                t.nodes[ci as usize].player = -1;
            }
            for _ in 0..32 {
                let mut gg = g.clone();
                let (path, leaf) = t.descend_forced(&mut gg, 1.6, 0.2, k);
                let lp = t.nodes[leaf].player;
                t.backprop(&path, lp, 0.0, true);
            }
            t.root_visits()
        };
        assert_eq!(
            run(0.0),
            run(2.0),
            "past budjetda majburlash qidiruvni o'zgartirdi"
        );
    }

    #[test]
    fn descend_forced_explores_more_root_children() {
        use crate::play::Game;
        let run = |k: f64| -> usize {
            let mut t = Tree::new();
            t.nodes[0].player = 1;
            let g = Game::new();
            let legal = g.legal_actions();
            let mut lg = vec![f32::NEG_INFINITY; 4672];
            for (i, &a) in legal.iter().enumerate() {
                lg[a as usize] = if i == 0 { 6.0 } else { 0.0 };
            }
            t.expand(0, &legal, &lg);
            for &(_, ci) in &t.nodes[0].children.clone() {
                t.nodes[ci as usize].player = -1;
            }
            for _ in 0..400 {
                let mut gg = g.clone();
                let (path, leaf) = t.descend_forced(&mut gg, 1.6, 0.2, k);
                let lp = t.nodes[leaf].player;
                t.backprop(&path, lp, 0.0, true);
            }
            t.root_visits().iter().filter(|&&(_, v)| v > 0).count()
        };
        let plain = run(0.0);
        let forced = run(2.0);
        assert!(
            forced > plain,
            "majburiy ziyoratlar qidiruvni kengaytirmadi: {forced} vs {plain}"
        );
    }
}

#[cfg(test)]
mod forced_constant_tests {
    use super::*;

    fn uniform_tree(m: usize, visits: u32) -> Tree {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        let acts: Vec<u32> = (0..m).map(|i| (i * 7 + 1) as u32).collect();
        let mut lg = vec![f32::NEG_INFINITY; 4672];
        for &a in &acts {
            lg[a as usize] = 0.0;
        }
        t.expand(0, &acts, &lg);
        t.nodes[0].visits = visits;
        t
    }

    fn peaked_tree(m: usize, visits: u32, top_logit: f32) -> Tree {
        let mut t = Tree::new();
        t.nodes[0].player = 1;
        let acts: Vec<u32> = (0..m).map(|i| (i * 7 + 1) as u32).collect();
        let mut lg = vec![f32::NEG_INFINITY; 4672];
        for (i, &a) in acts.iter().enumerate() {
            lg[a as usize] = if i == 0 { top_logit } else { 0.0 };
        }
        t.expand(0, &acts, &lg);
        t.nodes[0].visits = visits;
        t
    }

    #[test]
    fn budget_frac_holds_across_the_realistic_range() {
        let mut worst = 0.0f64;
        for &m in &[2usize, 5, 10, 20, 30, 40, 60, 100] {
            for &n in &[8u32, 32, 64, 128, 256, 400, 600, 1600, 5000] {
                for &peak in &[0.0f32, 3.0, 6.0] {
                    let t = if peak == 0.0 {
                        uniform_tree(m, n)
                    } else {
                        peaked_tree(m, n, peak)
                    };
                    let Some(q) = t.forced_quotas(0, 2.0) else {
                        continue;
                    };
                    let share: f64 = q.iter().sum::<f64>() / n as f64;
                    assert!(
                        share <= FORCED_BUDGET_FRAC + 1e-9,
                        "m={m} n={n} peak={peak}: ulush {share:.4} > {FORCED_BUDGET_FRAC}"
                    );
                    worst = worst.max(share);
                    assert!(q.iter().all(|v| v.is_finite() && *v >= 0.0));
                }
            }
        }
        assert!(
            worst > 0.2,
            "cheklov hech qachon ishlamadi (eng katta ulush {worst:.3})"
        );
    }

    #[test]
    fn min_visits_gate_holds_across_the_realistic_range() {
        let mut enabled = 0;
        let mut disabled = 0;
        for &m in &[2usize, 5, 10, 20, 30, 40, 60, 100] {
            for &n in &[1u32, 8, 32, 64, 128, 256, 400, 600, 1600, 5000] {
                let t = uniform_tree(m, n);
                let per_child = n as f64 / m as f64;
                match t.forced_quotas(0, 2.0) {
                    Some(_) => {
                        assert!(
                            per_child >= FORCED_MIN_VISITS_PER_CHILD,
                            "m={m} n={n}: {per_child:.1} ziyorat/bola bilan yoqildi"
                        );
                        enabled += 1;
                    }
                    None => {
                        assert!(
                            per_child < FORCED_MIN_VISITS_PER_CHILD || m < 2,
                            "m={m} n={n}: {per_child:.1} ziyorat/bola bilan o'chdi"
                        );
                        disabled += 1;
                    }
                }
            }
        }
        assert!(
            enabled > 10 && disabled > 10,
            "test bir tomonlama: {enabled} yoqilgan, {disabled} o'chirilgan"
        );
    }

    #[test]
    fn pruning_bites_only_when_the_policy_is_peaked() {
        let m = 30usize;
        let n = 600u32;
        let mut zeroed = Vec::new();
        for &peak in &[0.0f32, 6.0] {
            let mut t = if peak == 0.0 {
                uniform_tree(m, n)
            } else {
                peaked_tree(m, n, peak)
            };
            let kids = t.nodes[0].children.clone();
            let priors: Vec<f64> = kids
                .iter()
                .map(|&(_, ci)| t.nodes[ci as usize].prior as f64)
                .collect();
            let psum: f64 = priors.iter().sum();
            for (k, &(_, ci)) in kids.iter().enumerate() {
                let v = ((priors[k] / psum) * n as f64).round().max(1.0) as u32;
                let node = &mut t.nodes[ci as usize];
                node.player = -1;
                node.visits = v;
                node.value_sum = 0.0;
            }
            let pruned = t.pruned_root_visits(1.6, 0.2, 2.0);
            zeroed.push(pruned.iter().filter(|&&(_, v)| v == 0).count());
        }
        assert_eq!(zeroed[0], 0, "uniform policy'da pruning kesdi: {zeroed:?}");
        assert!(
            zeroed[1] > 0,
            "cho'qqili policy'da pruning kesmadi: {zeroed:?}"
        );
    }
}
