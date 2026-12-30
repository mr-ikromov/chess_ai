from __future__ import annotations

import os
import re
import sys
import json
import actors
import pytest
import threading
import subprocess
from network import ChessNet
import chess_engine_rs as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _config(**kw):
    cfg = {"n_parallel": 2, "sims": 4, "c_puct": 1.6, "fpu": 0.2, "dirichlet_alpha": 0.3,
               "dirichlet_eps": 0.25, "temp_moves": 4, "temp_linear": False, "temp_endgame": 0.0,
               "leaves_per_wave": 2, "fast_sims": 0, "full_search_prob": 1.0, "forced_playout_k": 0.0,
               "resign_threshold": -1.0, "resign_playthrough": 0.1}
    cfg.update(kw)
    return cfg

def test_actor_games_reach_the_learner_exactly_once(tmp_path):
    d = str(tmp_path)
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    actors.publish_model(d, net, _config(), version=0)
    assert actors.run_actor(d, 3, games_per_chunk=2, max_chunks=2) == 2
    replay = rs.Replay(100_000)
    inbox = actors.ActorInbox(d)
    n, stats = inbox.collect(replay, min_games=4, timeout=5)
    assert n > 0 and replay.size() == n
    assert stats.games >= 4
    assert stats.white_wins + stats.black_wins + stats.draws == stats.games
    assert stats.total_plies >= n
    with pytest.raises(TimeoutError, match="aktyorlardan"):
        inbox.collect(replay, min_games=1, timeout=0.5, poll=0.1)
    assert replay.size() == n

def test_actor_follows_new_model_and_stops_on_signal(tmp_path):
    d = str(tmp_path)
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    actors.publish_model(d, net, _config(), version=0)
    th = threading.Thread(target=actors.run_actor, args=(d, 0),
                          kwargs={"games_per_chunk": 1, "max_chunks": 50})
    th.start()
    inbox, replay = actors.ActorInbox(d), rs.Replay(100_000)
    inbox.collect(replay, min_games=1, timeout=60, poll=0.1)
    actors.publish_model(d, net, _config(sims=6), version=1)
    seen = set()
    for _ in range(40):
        inbox.collect(replay, min_games=1, timeout=60, poll=0.1)
        for p in inbox.seen:
            with open(p) as f:
                seen.add(json.load(f)["version"])
        if 1 in seen:
            break
    open(os.path.join(d, "STOP"), "w").close()
    th.join(timeout=60)
    assert not th.is_alive()
    assert seen >= {0, 1}

def test_train_learns_from_an_actor_process(tmp_path):
    d, ck = str(tmp_path / "shared"), str(tmp_path / "ck")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    actor = subprocess.Popen([sys.executable, "actors.py", "--dir", d, "--id", "1",
                              "--device", "cpu", "--games-per-chunk", "2"], cwd=ROOT, env=env)
    try:
        r = subprocess.run(
            [sys.executable, "train.py", "--ckpt-dir", ck, "--actor-dir", d, "--d-model", "32",
             "--n-layers", "1", "--n-heads", "4", "--sims", "4", "--sims-final", "4",
             "--parallel", "2", "--games-per-iter", "2", "--iterations", "2", "--min-buffer", "50",
             "--hours", "1", "--device", "cpu", "--no-compile", "--precision", "fp32", "--log-dir", "none",
             "--actor-timeout", "300"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    finally:
        open(os.path.join(d, "STOP"), "w").close()
        actor.wait(timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert out.count("[METRICS]") == 2
    steps = re.search(r"\[METRICS\] iter=2 .*? steps=(\d+)", out)
    assert steps and int(steps[1]) > 0, "o'quvchi aktyor o'yinlaridan o'rganmadi"
    assert os.path.exists(os.path.join(d, "model.pt"))
