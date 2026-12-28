import sys
import numpy as np
from mcts import MCTS
import chess_engine as py
from records import records
import chess_engine_rs as rs

SIMS = 48
TOL = 0.02

def make_eval():
    idx = np.arange(py.ACTION_SIZE, dtype=np.float64)
    def ev(x: np.ndarray):
        base = (x.sum(axis=1) * 0.001).astype(np.float64)
        logits = np.sin(idx[None, :] * 0.017 + base[:, None]).astype(np.float32)
        values = np.tanh(base * 0.5).astype(np.float32)
        return logits, values
    return ev

FPU = 0.2

def python_root_dist(fen, ev, sims=SIMS):
    st = py.GameState(py.chess.Board(fen)) if fen != "startpos" else py.GameState()
    m = MCTS(ev, c_puct=1.6, seed=42, fpu=FPU)
    root = m.run(st, sims=sims, add_noise=False)
    total = sum(ch.n for ch in root.children.values())
    return {int(a): root.children[a].n / max(total, 1) for a in root.children}

def rust_root_dist(fen, ev, sims=SIMS):
    forest = rs.SelfPlayForest(
        1,
        1,
        sims,
        1.6,
        0.3,
        0.0,
        0,
        0,
        1,
        42,
        False,
        FPU,
        -1.0,
        0.0,
    )
    if not forest.seed_fen(
        fen if fen != "startpos" else "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ):
        return None
    waves = 0
    while not forest.is_done() and waves < 5000:
        x = forest.collect()
        m = x.shape[0]
        if m == 0:
            forest.apply(
                np.zeros((0, rs.action_size()), dtype=np.float32), np.zeros(0, dtype=np.float32)
            )
        else:
            logits, values = ev(x)
            forest.apply(logits, values)
        waves += 1
    replay = rs.Replay(1000)
    if replay.push_selfplay(forest) == 0:
        return None
    first = records(replay)[0]
    dist = dict.fromkeys(rs.GameState.from_fen(first.fen).legal_actions(), 0.0)
    dist.update(first.policy)
    return dist

def main():
    n_positions = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    rng = np.random.default_rng(0)
    ev = make_eval()
    total = 0
    action_mismatch = 0
    dist_mismatch = 0
    max_dev_all = 0.0
    fens = ["startpos"]
    for _ in range(n_positions):
        st = py.GameState()
        for _ in range(int(rng.integers(0, 24))):
            w, acts = st.status()
            if w is not None:
                break
            st.apply(int(acts[int(rng.integers(0, len(acts)))]))
        w, _ = st.status()
        if w is None:
            fens.append(st.fen())
    for fen in fens:
        pd = python_root_dist(fen, ev)
        rd = rust_root_dist(fen, ev)
        if pd is None or rd is None:
            continue
        total += 1
        if set(pd.keys()) != set(rd.keys()):
            action_mismatch += 1
            print(f"  ACTION MISMATCH: fen={fen[:30]}")
            continue
        max_dev = max(abs(pd[a] - rd.get(a, 0.0)) for a in pd)
        max_dev_all = max(max_dev_all, max_dev)
        if max_dev > TOL:
            dist_mismatch += 1
            print(f"  DIST DEV {max_dev:.3f} > {TOL}: fen={fen[:40]}")
    print(f"\nTekshirildi: {total} pozitsiya (per-action visit taqsimoti)")
    print(f"  Action to'plami mismatch: {action_mismatch}")
    print(f"  Taqsimot mismatch (>{TOL}): {dist_mismatch}")
    print(f"  Eng katta per-action farq: {max_dev_all:.4f}")
    if action_mismatch == 0 and dist_mismatch == 0:
        print(f"MCTS DIFFERENTIAL TEST O'TDI — Python == Rust (visit taqsimoti, tol={TOL})")
    else:
        print("FARQ BOR!")
        sys.exit(1)

def test_mcts_equivalence():
    import pytest
    pytest.importorskip("chess_engine_rs")
    ev = make_eval()
    rng = np.random.default_rng(0)
    for _ in range(8):
        st = py.GameState()
        for _ in range(int(rng.integers(0, 20))):
            w, acts = st.status()
            if w is not None:
                break
            st.apply(int(acts[int(rng.integers(0, len(acts)))]))
        w, _ = st.status()
        if w is not None:
            continue
        fen = st.fen()
        pd = python_root_dist(fen, ev)
        rd = rust_root_dist(fen, ev)
        assert pd is not None and rd is not None
        assert set(pd.keys()) == set(rd.keys()), f"action to'plami farqi: {fen}"
        max_dev = max(abs(pd[a] - rd.get(a, 0.0)) for a in pd)
        assert max_dev <= TOL, f"visit taqsimoti farqi {max_dev:.3f} > {TOL}: {fen}"

def python_reuse_dists(ev, n_moves, sims=SIMS):
    from mcts import visit_distribution
    st = py.GameState()
    m = MCTS(ev, c_puct=1.6, seed=42, fpu=FPU)
    root = None
    dists, moves = [], []
    for _ in range(n_moves):
        w, _ = st.status()
        if w is not None:
            break
        root = m.run(st, root=root, sims=sims, add_noise=False)
        acts, v = visit_distribution(root)
        dists.append({int(a): float(vi) for a, vi in zip(acts, v, strict=True)})
        best_v = v.max()
        a = min(int(acts[j]) for j in range(len(acts)) if v[j] == best_v)
        moves.append(st.action_to_move(a).uci())
        st.apply(a)
        root = root.children.get(a)
    return dists, moves

def rust_reuse_dists_along(ev, moves, sims=SIMS):
    s = rs.Searcher(sims=sims, c_puct=1.6, fpu=FPU, leaves_per_wave=1)
    dists = []
    for i in range(len(moves) + 1):
        s.set_position(None, moves[:i])
        waves = 0
        while not s.is_done():
            x = s.collect()
            if x.shape[0] > 0:
                logits, values = ev(x)
                s.apply(
                    np.ascontiguousarray(logits, dtype=np.float32),
                    np.ascontiguousarray(values, dtype=np.float32),
                )
            waves += 1
            assert waves < 20000, "qidiruv tugamadi"
        rv = s.root_visits()
        tot = sum(v for _, v in rv)
        dists.append({int(a): v / max(tot, 1) for a, v in rv})
    return dists

def test_tree_reuse_equivalence():
    import pytest
    pytest.importorskip("chess_engine_rs")
    ev = make_eval()
    pd, moves = python_reuse_dists(ev, 4)
    assert len(pd) >= 3, "kamida 3 yurish kerak"
    rd = rust_reuse_dists_along(ev, moves[: len(pd) - 1])
    for i in range(len(pd)):
        assert set(pd[i].keys()) == set(rd[i].keys()), f"yurish {i}: action to'plami farqi"
        dev = max(abs(pd[i][a] - rd[i].get(a, 0.0)) for a in pd[i])
        assert dev <= TOL, f"yurish {i}: reuse taqsimoti farqi {dev:.3f} > {TOL}"

if __name__ == "__main__":
    main()
