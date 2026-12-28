import time
import torch
import train
import pytest
import numpy as np
import chess_engine_rs as rs
from selfplay import SelfPlay
from chess_engine import ACTION_SIZE

def flat_eval(x):
    return np.zeros((x.shape[0], ACTION_SIZE), np.float32), np.zeros(x.shape[0], np.float32)

def _fill(continuous: bool) -> float:
    batches = []
    def ev(x):
        batches.append(x.shape[0])
        return flat_eval(x)
    sp = SelfPlay(ev, n_parallel=8, sims=8, leaves_per_wave=1, seed=2,
                  opening_random_plies=8, continuous=continuous)
    replay = rs.Replay(100_000)
    for _ in range(3):
        sp.play_games(8, replay, show_progress=False)
    return float(np.mean(batches)) / 8

def test_continuous_selfplay_keeps_the_batch_full():
    one_shot, continuous = _fill(False), _fill(True)
    assert continuous > 0.95, continuous
    assert one_shot < continuous - 0.1, (one_shot, continuous)

def test_continuous_games_carry_over_between_calls():
    sp = SelfPlay(flat_eval, n_parallel=6, sims=4, seed=1, continuous=True)
    replay = rs.Replay(100_000)
    total = 0
    for _ in range(4):
        n, stats = sp.play_games(3, replay, show_progress=False)
        assert 3 <= stats.games <= 6
        assert stats.white_wins + stats.black_wins + stats.draws == stats.games
        assert stats.total_plies > 0
        total += n
    assert replay.size("selfplay") == total
    assert sp._forests[0].finished_games >= 12

def test_continuous_selfplay_follows_new_sims():
    calls = []
    def ev(x):
        calls.append(x.shape[0])
        return flat_eval(x)
    sp = SelfPlay(ev, n_parallel=4, sims=4, leaves_per_wave=1, seed=9, continuous=True)
    replay = rs.Replay(100_000)
    per_record = []
    for sims in (4, 32):
        sp.sims = sims
        sp.play_games(4, replay, show_progress=False)
        calls.clear()
        n, _ = sp.play_games(4, replay, show_progress=False)
        per_record.append(sum(calls) / max(n, 1))
    assert per_record[1] > 3 * per_record[0], per_record

def test_play_games_rejects_zero_games():
    with pytest.raises(ValueError):
        SelfPlay(flat_eval, continuous=True).play_games(0, rs.Replay(10), show_progress=False)

class _SlowNet(torch.nn.Module):
    def __init__(self, oom_above: int | None = None) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.oom_above = oom_above

    def forward(self, x):
        b = x.shape[0]
        if self.oom_above and b > self.oom_above:
            raise RuntimeError("CUDA out of memory (sinov)")
        time.sleep(0.02 * max(1.0, b / 128))
        return torch.zeros(b, ACTION_SIZE), torch.zeros(b, 3), None

def test_autotune_parallel_picks_the_smallest_batch_at_full_speed():
    net = _SlowNet().train()
    parallel, batch, speed = train.autotune_parallel(net, "cpu", False, torch.float16, 8, max_batch=512)
    assert batch == 128 and parallel == 16
    assert 4000 < speed < 7000
    assert net.training, "o'lchovdan keyin trening rejimi tiklanishi kerak"
    one_leaf, _, _ = train.autotune_parallel(net, "cpu", False, torch.float16, 1, max_batch=512)
    assert one_leaf == 128

def test_autotune_parallel_stops_at_out_of_memory():
    _, batch, _ = train.autotune_parallel(_SlowNet(oom_above=64), "cpu", False, torch.float16, 1,
                                         max_batch=512)
    assert batch == 64

def test_stats_report_wave_fill_and_eval_time():
    def slow_eval(x):
        time.sleep(0.001)
        return flat_eval(x)
    sp = SelfPlay(slow_eval, n_parallel=8, sims=8, leaves_per_wave=1, seed=2, continuous=True)
    replay = rs.Replay(100_000)
    t0 = time.time()
    _, first = sp.play_games(8, replay, show_progress=False)
    _, second = sp.play_games(8, replay, show_progress=False)
    total = time.time() - t0
    assert second.wave_fill > 0.95, second.wave_fill
    assert 0.0 < first.eval_secs + second.eval_secs < total

def test_endgame_temperature_reaches_running_forests():
    calls = []
    class Spy:
        def __init__(self, forest):
            self._f = forest
        def __getattr__(self, name):
            return getattr(self._f, name)
        def set_temp_endgame(self, tau):
            calls.append(tau)
            self._f.set_temp_endgame(tau)
    class NoReplay:
        def push_selfplay(self, forest):
            return 0
    sp = SelfPlay(flat_eval, n_parallel=2, sims=4, seed=1, continuous=True, temp_endgame=1.0)
    sp._forests = [Spy(sp._new_forest(2, 2**32 - 1, 1))]
    replay = NoReplay()
    sp.play_games(1, replay, show_progress=False)
    sp.temp_endgame = 0.25
    sp.play_games(1, replay, show_progress=False)
    assert calls[-1] == 0.25 and 1.0 in calls
