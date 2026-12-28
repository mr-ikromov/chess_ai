from __future__ import annotations

import time
import chess
import pytest
import numpy as np
from chess_engine import ACTION_SIZE, GameState
from mcts import MCTS, Node, visit_distribution

def flat_eval(x):
    return (np.zeros((x.shape[0], ACTION_SIZE), dtype=np.float32),
            np.zeros(x.shape[0], dtype=np.float32))

def test_node_q_is_zero_before_any_visit():
    n = Node(0.5)
    assert n.q == 0.0
    assert n.prior == 0.5
    assert not n.is_expanded
    n.n, n.w = 4, 2.0
    assert n.q == 0.5

def test_best_child_raises_on_expanded_node_without_children():
    m = MCTS(flat_eval, seed=0)
    root = Node(1.0)
    root.is_expanded = True
    with pytest.raises(RuntimeError, match="children bo'sh"):
        m._best_child(root)

def test_prepare_leaf_marks_terminal_positions():
    m = MCTS(flat_eval, seed=0)
    leaf = Node(1.0)
    st = GameState(chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"))
    assert m.prepare_leaf(leaf, st) is None
    assert leaf.terminal_value == -1.0
    leaf2 = Node(1.0)
    st2 = GameState(chess.Board("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1"))
    assert m.prepare_leaf(leaf2, st2) is None
    assert leaf2.terminal_value == 0.0

def test_run_backpropagates_terminal_leaves():
    st = GameState(chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"))
    m = MCTS(flat_eval, seed=0)
    root = m.run(st, sims=200)
    assert root.n == 201
    assert root.q > 0.0, "yutadigan pozitsiyada Q musbat bo'lishi kerak"
    best = max(root.children.items(), key=lambda kv: kv[1].n)[0]
    mv = st.action_to_move(best)
    b = st.board.copy()
    b.push(mv)
    assert b.is_checkmate(), "mat topilmadi"

def test_run_on_terminal_root_does_not_expand():
    st = GameState(chess.Board("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1"))
    m = MCTS(flat_eval, seed=0)
    root = m.run(st, sims=25)
    assert root.terminal_value == 0.0
    assert root.children == {}
    assert root.n == 25, "terminal root har simulyatsiyada backprop bo'lishi kerak"

def test_add_noise_mixes_priors_and_keeps_distribution():
    st = GameState()
    m = MCTS(flat_eval, dirichlet_alpha=0.3, dirichlet_eps=0.25, seed=1)
    root = m.run(st, sims=1)
    before = {a: c.prior for a, c in root.children.items()}
    m.add_noise(root)
    after = {a: c.prior for a, c in root.children.items()}
    assert abs(sum(after.values()) - 1.0) < 1e-5, "priorlar taqsimot bo'lib qolishi kerak"
    assert any(abs(after[a] - before[a]) > 1e-6 for a in before), "noise ta'sir qilmadi"

def test_add_noise_on_empty_root_is_safe():
    m = MCTS(flat_eval, seed=0)
    m.add_noise(Node(1.0))

def test_run_with_noise_differs_between_seeds():
    st = GameState()
    dists = []
    for seed in (1, 2, 3):
        m = MCTS(flat_eval, seed=seed)
        root = m.run(st, sims=40, add_noise=True)
        dists.append(tuple(sorted((a, c.n) for a, c in root.children.items())))
    assert len(set(dists)) > 1, "noise seed'ga bog'liq emas"

def test_run_without_noise_is_deterministic():
    st = GameState()
    out = []
    for _ in range(2):
        m = MCTS(flat_eval, seed=5)
        root = m.run(st, sims=40, add_noise=False)
        out.append(tuple(sorted((a, c.n) for a, c in root.children.items())))
    assert out[0] == out[1]

def test_pump_callback_is_invoked():
    calls = {"n": 0}
    def pump():
        calls["n"] += 1
    MCTS(flat_eval, seed=0).run(GameState(), sims=64, pump=pump)
    assert calls["n"] >= 4, f"pump {calls['n']} marta chaqirildi"

def test_time_limit_stops_search_early():
    st = GameState()
    t0 = time.time()
    root = MCTS(flat_eval, seed=0).run(st, sims=10_000_000, time_limit=0.25)
    elapsed = time.time() - t0
    assert elapsed < 20.0, f"vaqt limiti hurmat qilinmadi ({elapsed:.1f}s)"
    assert root.n < 10_000_000

def test_visit_distribution_normalises_visits():
    root = MCTS(flat_eval, seed=0).run(GameState(), sims=50)
    acts, pi = visit_distribution(root)
    assert len(acts) == len(GameState().legal_actions())
    assert abs(pi.sum() - 1.0) < 1e-5
    assert (pi >= 0).all()

def test_visit_distribution_is_uniform_when_no_visits():
    root = Node(1.0)
    for a in (10, 20, 30):
        root.children[a] = Node(1 / 3)
    acts, pi = visit_distribution(root)
    assert acts == [10, 20, 30]
    assert np.allclose(pi, 1 / 3)
    assert abs(pi.sum() - 1.0) < 1e-6

def test_visit_distribution_on_empty_root():
    acts, pi = visit_distribution(Node(1.0))
    assert acts == []
    assert pi.shape == (0,)

def test_tree_reuse_accumulates_visits():
    st = GameState()
    m = MCTS(flat_eval, seed=3)
    root = m.run(st, sims=40)
    best = max(root.children.items(), key=lambda kv: kv[1].n)[0]
    child = root.children[best]
    before = child.n
    st.apply(best)
    root2 = m.run(st, root=child, sims=40)
    assert root2 is child
    assert root2.n >= before + 40, "qayta ishlatilgan daraxt ziyoratlarni saqlamadi"

def test_virtual_loss_is_reverted_after_backprop():
    root = MCTS(flat_eval, seed=0).run(GameState(), sims=60)
    assert root.vloss == 0
    for child in root.children.values():
        assert child.vloss == 0, "bolada virtual loss qoldi"
