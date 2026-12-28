from __future__ import annotations

import os
import chess
import train
import pytest
import numpy as np
import chess_engine as ce
import chess_engine_rs as rs
from selfplay import SelfPlay
from records import play, records

START = chess.STARTING_FEN

def uniform(fen):
    acts = rs.GameState.from_fen(fen).legal_actions()
    return acts, [1.0 / len(acts)] * len(acts)

def random_game(seed, plies):
    rng = np.random.default_rng(seed)
    b = chess.Board()
    out = []
    while len(out) < plies and not b.is_game_over(claim_draw=True):
        past, tmp = [b.fen()], b.copy()
        while tmp.move_stack and len(past) < 9:
            tmp.pop()
            past.append(tmp.fen())
        acts, p = uniform(b.fen())
        out.append((b.copy(), (past, acts, p, seed % 3, 0.25, len(out) + 1,
                               b.is_repetition(2), b.is_repetition(3))))
        moves = list(b.legal_moves)
        b.push(moves[int(rng.integers(len(moves)))])
    return out

def test_batch_equals_the_independent_python_encoder():
    checked = 0
    for seed in range(6):
        for board, rec in random_game(seed, 120)[::5]:
            r = rs.Replay(1)
            r.push("selfplay", [rec])
            b = r.batch(3, selfplay=1)
            ref = ce.GameState(board.copy())
            assert np.array_equal(b["x"][0], ref.encode()), board.fen()
            assert set(np.flatnonzero(b["legal"][0])) == set(ref.status()[1])
            assert b["legal"].sum() == board.legal_moves.count()
            checked += 1
    assert checked > 80

def test_mirrored_batch_is_the_mirrored_board():
    mirrored = kept = 0
    for seed in range(20):
        for board, rec in random_game(seed, 160)[40::9]:
            r = rs.Replay(1)
            r.push("selfplay", [(rec[0][:1], *rec[1:6], False, False)])
            x = r.batch(1, selfplay=1, mirror=1.0)["x"][0]
            want = board.copy(stack=False)
            if board.castling_rights:
                kept += 1
            else:
                want = want.transform(chess.flip_horizontal)
                want.turn = board.turn
                mirrored += 1
            assert np.array_equal(x, np.asarray(rs.GameState.from_fen(want.fen()).encode(),
                                                np.float32)), board.fen()
    assert mirrored > 50 and kept > 5

def test_legal_mask_is_true_legality_not_target_support():
    acts, _ = uniform(START)
    r = rs.Replay(4)
    r.push("selfplay", [([START], acts[:3], [0.5, 0.25, 0.25], 0, 0.0, 10, False, False)])
    b = r.batch(0, selfplay=1)
    assert b["legal"].sum() == 20
    assert b["pi"][0, acts[:3]] == pytest.approx([0.5, 0.25, 0.25], abs=1e-4)
    assert np.count_nonzero(b["pi"]) == 3

@pytest.mark.parametrize(("rec", "why"), [
    ((["bu fen emas"], [1], [1.0], 0, 0.0, 1, False, False), "FEN"),
    (([], [1], [1.0], 0, 0.0, 1, False, False), "FEN yo'q"),
    (([START], [1, 2], [1.0], 0, 0.0, 1, False, False), "teng emas"),
    (([START], [4671], [1.0], 0, 0.0, 1, False, False), "qonuniy"),
    ((["8/8/8/8/8/5k2/6q1/7K w - - 0 1"], [1], [1.0], 2, -1.0, 1, False, False), "yurish yo'q"),
])
def test_bad_records_are_refused(rec, why):
    r = rs.Replay(4)
    with pytest.raises(ValueError, match=why):
        r.push("selfplay", [rec])
    assert r.size() == 0

def test_wrong_requests_fail_clearly():
    r = rs.Replay(4)
    with pytest.raises(ValueError, match="bo'sh"):
        r.batch(0, selfplay=4)
    with pytest.raises(ValueError, match="bo'sh partiya"):
        r.batch(0)
    with pytest.raises(ValueError, match="noma'lum manba"):
        r.size("kitob")
    with pytest.raises(ValueError, match="joy ajratilmagan"):
        r.push("teacher", [([START], *uniform(START), 1, 0.0, 1, False, False)])
    with pytest.raises(IndexError):
        r.get("selfplay", 0)

def test_selfplay_records_survive_the_disk(tmp_path):
    def ev(x):
        rng = np.random.default_rng(int(abs(x.sum() * 1000)) % 2**31)
        return (rng.normal(size=(len(x), rs.action_size())).astype(np.float32),
                np.zeros(len(x), np.float32))
    sp = SelfPlay(ev, n_parallel=4, sims=16, seed=3)
    want, _ = play(sp, 4)
    r = rs.Replay(100_000)
    sp.play_games(4, r, show_progress=False)
    assert r.save(str(tmp_path / "d")) == len(want)
    back = rs.Replay(100_000)
    train.load_replay(back, str(tmp_path / "d"))
    assert records(back) == want
    size = sum(f.stat().st_size for f in (tmp_path / "d").iterdir())
    assert size / len(want) < 250, f"{size / len(want):.0f} bayt/pozitsiya"

def test_damaged_file_is_reported_and_the_rest_is_kept(tmp_path, capsys):
    r = rs.Replay(100)
    for n in (5, 7):
        r.push("selfplay", [([START], *uniform(START), 1, 0.0, 1, False, False)] * n)
        r.save(str(tmp_path))
    first = sorted(os.listdir(tmp_path))[0]
    raw = bytearray((tmp_path / first).read_bytes())
    raw[-4] ^= 0xFF
    (tmp_path / first).write_bytes(raw)
    back = rs.Replay(100)
    train.load_replay(back, str(tmp_path))
    out = capsys.readouterr().out
    assert back.size() == 7
    assert "buzuq" in out and first in out
    assert (tmp_path / (first + ".buzuq")).exists()

def test_replay_ratio_is_exact_for_any_batch_and_pace():
    rng = np.random.default_rng(0)
    for ratio, batch in [(1.0, 512), (3.0, 4096), (0.5, 64)]:
        ctl = train.ReplayRatio(ratio)
        new = used = 0
        for _ in range(300):
            n = int(rng.integers(0, 5000))
            new += n
            ctl.add(n)
            used += ctl.take(batch) * batch
        assert 0 <= ratio * new - used < batch
