from __future__ import annotations

import math
import time
import numpy as np
from chess_engine import GameState
from collections.abc import Callable

EvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

class Node:
    __slots__ = (
        "prior",
        "player",
        "n",
        "w",
        "vloss",
        "children",
        "is_expanded",
        "terminal_value",
        "pending",
    )

    def __init__(self, prior: float = 1.0) -> None:
        self.prior: float = prior
        self.player: int = 0
        self.n: int = 0
        self.w: float = 0.0
        self.vloss: int = 0
        self.children: dict[int, Node] = {}
        self.is_expanded: bool = False
        self.terminal_value: float | None = None
        self.pending: list[int] | None = None

    @property
    def q(self) -> float:
        return self.w / self.n if self.n > 0 else 0.0

class MCTS:
    def __init__(
        self,
        eval_fn: EvalFn,
        c_puct: float = 1.6,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        seed: int | None = None,
        fpu: float = 0.2,
    ) -> None:
        self.eval_fn = eval_fn
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.fpu = fpu
        self.rng = np.random.default_rng(seed)

    def _c_puct_at(self, parent_n: int) -> float:
        c_base = 19652.0
        return self.c_puct + math.log((1.0 + parent_n + c_base) / c_base)

    def _best_child(self, node: Node) -> tuple[int, Node]:
        c_puct = self._c_puct_at(node.n + node.vloss)
        sqrt_n = math.sqrt(node.n + node.vloss + 1)
        parent_q = node.w / node.n if node.n > 0 else 0.0
        visited_prior = sum(ch.prior for ch in node.children.values() if ch.n + ch.vloss > 0)
        fpu_q = parent_q - self.fpu * math.sqrt(max(visited_prior, 0.0))
        best_a, best_c, best_s = -1, None, -1e18
        for a, ch in node.children.items():
            nv = ch.n + ch.vloss
            if nv > 0:
                w_signed = ch.w if ch.player == node.player else -ch.w
                q = (w_signed - ch.vloss) / nv
            else:
                q = fpu_q
            s = q + c_puct * ch.prior * sqrt_n / (1 + nv)
            if s > best_s:
                best_a, best_c, best_s = a, ch, s
        if best_c is None:
            raise RuntimeError("_best_child: children bo'sh (expanded tugunda)")
        return best_a, best_c

    def collect(self, root: Node, root_state: GameState) -> tuple[list[Node], Node, GameState]:
        st = root_state.clone()
        node, path = root, [root]
        node.vloss += 1
        while node.is_expanded and node.terminal_value is None:
            a, child = self._best_child(node)
            st.apply(a)
            node = child
            node.vloss += 1
            path.append(node)
        return path, node, st

    def prepare_leaf(self, leaf: Node, st: GameState) -> np.ndarray | None:
        winner, acts = st.status()
        leaf.player = st.player
        if winner is not None:
            leaf.terminal_value = 0.0 if winner == 0 else (1.0 if winner == st.player else -1.0)
            return None
        leaf.pending = acts
        return st.encode()

    def finish_leaf(self, leaf: Node, st: GameState, logits: np.ndarray) -> None:
        acts = leaf.pending or []
        leaf.pending = None
        canon = np.asarray(acts, dtype=np.int64)
        sel = logits[canon].astype(np.float64)
        sel -= sel.max()
        p = np.exp(sel)
        p /= p.sum()
        for a, pr in zip(acts, p, strict=True):
            leaf.children[a] = Node(float(pr))
        leaf.is_expanded = True

    def backprop(
        self, path: list[Node], leaf_player: int, value: float, revert_vloss: bool = False
    ) -> None:
        for node in path:
            if revert_vloss:
                node.vloss -= 1
            node.n += 1
            node.w += value if node.player == leaf_player else -value

    def add_noise(self, root: Node) -> None:
        n = len(root.children)
        if n == 0:
            return
        noise = self.rng.dirichlet([self.dirichlet_alpha] * n)
        for ch, x in zip(root.children.values(), noise, strict=True):
            ch.prior = (1 - self.dirichlet_eps) * ch.prior + self.dirichlet_eps * float(x)

    def run(
        self,
        state: GameState,
        root: Node | None = None,
        sims: int = 200,
        add_noise: bool = False,
        time_limit: float | None = None,
        pump: Callable[[], None] | None = None,
    ) -> Node:
        t0 = time.time()
        if root is None:
            root = Node(1.0)
        if not root.is_expanded and root.terminal_value is None:
            x = self.prepare_leaf(root, state.clone())
            if x is not None:
                logits, vals = self.eval_fn(x[None])
                self.finish_leaf(root, state, logits[0])
                self.backprop([root], root.player, float(vals[0]))
        if add_noise:
            self.add_noise(root)
        for i in range(sims):
            path, leaf, st = self.collect(root, state)
            if leaf.terminal_value is not None:
                self.backprop(path, leaf.player, leaf.terminal_value, revert_vloss=True)
            else:
                x = self.prepare_leaf(leaf, st)
                if x is None:
                    self.backprop(path, leaf.player, leaf.terminal_value, revert_vloss=True)
                else:
                    logits, vals = self.eval_fn(x[None])
                    self.finish_leaf(leaf, st, logits[0])
                    self.backprop(path, leaf.player, float(vals[0]), revert_vloss=True)
            if pump is not None and (i & 15) == 0:
                pump()
            if time_limit is not None and time.time() - t0 > time_limit:
                break
        return root

def visit_distribution(root: Node) -> tuple[list[int], np.ndarray]:
    acts = list(root.children.keys())
    v = np.array([root.children[a].n for a in acts], dtype=np.float32)
    s = float(v.sum())
    if s > 0:
        v /= s
    else:
        v[:] = 1.0 / max(len(acts), 1)
    return acts, v
