from __future__ import annotations

import os
import sys
import time
import pytest
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    import torch
    from network import ChessNet
    net = ChessNet(d_model=32, n_layers=1, n_heads=4)
    path = tmp_path_factory.mktemp("ckpt") / "m.pt"
    torch.save({"model": net.state_dict(), "hparams": net.hparams}, path)
    return str(path)

def run_uci(ckpt: str, commands: str, timeout: int = 180) -> str:
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "play.py"), "--ckpt", ckpt, "--sims", "24", "--leaves-per-wave", "4"],
        input=commands,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=ROOT,
    )
    assert proc.returncode == 0, f"dvigatel xato bilan tugadi:\n{proc.stderr}"
    return proc.stdout

def run_uci_steps(ckpt: str, steps: list[tuple[list[str], str]], sims: int = 200,
                  timeout: int = 180) -> list[str]:
    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "play.py"), "--ckpt", ckpt,
         "--sims", str(sims), "--leaves-per-wave", "8"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, cwd=ROOT,
    )
    moves: list[str] = []
    try:
        for setup, go in steps:
            for line in [*setup, go]:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
            deadline = time.time() + timeout
            got = None
            while time.time() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                if line.startswith("bestmove"):
                    got = line.split()[1]
                    break
            assert got is not None, f"bestmove kelmadi: {go}"
            moves.append(got)
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=20)
        return moves
    finally:
        if proc.poll() is None:
            proc.kill()

def run_uci_session(ckpt: str, setup: list[str], go: str, sims: int = 200,
                    timeout: int = 180) -> str:
    mv = run_uci_steps(ckpt, [(setup, go)], sims=sims, timeout=timeout)[0]
    return f"bestmove {mv}"

def test_uci_handshake(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\nisready\nquit\n")
    assert "id name" in out
    assert "uciok" in out
    assert "readyok" in out

def test_bestmove_is_legal_from_startpos(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\nisready\nposition startpos\ngo nodes 24\nquit\n")
    line = [x for x in out.splitlines() if x.startswith("bestmove")]
    assert line, f"bestmove qaytmadi:\n{out}"
    mv = line[-1].split()[1]
    assert mv in _legal_uci(None, []), f"{mv} boshlang'ich pozitsiyada legal emas"

def test_position_with_moves_is_accepted(tiny_ckpt):
    out = run_uci_session(
        tiny_ckpt,
        ["uci", "isready", "position startpos moves e2e4 e7e5"],
        "go nodes 24",
    )
    mv = [x.split()[1] for x in out.splitlines() if x.startswith("bestmove")][0]
    assert mv in _legal_uci(None, ["e2e4", "e7e5"]), f"{mv} legal emas:\n{out}"

def test_engine_finds_mate_in_one(tiny_ckpt):
    out = run_uci_session(
        tiny_ckpt,
        ["uci", "isready", "position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"],
        "go nodes 200",
    )
    mv = [x.split()[1] for x in out.splitlines() if x.startswith("bestmove")][0]
    assert mv == "a1a8", f"mat-1 topilmadi, o'ynaldi: {mv}\n{out}"

def test_terminal_position_returns_none(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nisready\nposition fen k7/8/1Q6/2K5/8/8/8/8 b - - 0 1\ngo nodes 24\nquit\n",
    )
    assert "bestmove (none)" in out

def test_movetime_is_respected(tiny_ckpt):
    import time
    t0 = time.time()
    out = run_uci(
        tiny_ckpt, "uci\nisready\nposition startpos\ngo movetime 400\nquit\n", timeout=180
    )
    assert "bestmove" in out
    assert time.time() - t0 < 120

def test_illegal_position_does_not_crash(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\nposition startpos moves e2e5\ngo nodes 24\nquit\n")
    assert "pozitsiya xatosi" in out
    assert "bestmove" in out

def _legal_uci(fen, moves):
    import chess
    b = chess.Board() if fen is None else chess.Board(fen)
    for m in moves:
        b.push_uci(m)
    return {m.uci() for m in b.legal_moves}

def test_go_infinite_can_be_stopped(tiny_ckpt):
    import time
    t0 = time.time()
    out = run_uci(
        tiny_ckpt,
        "uci\nisready\nposition startpos\ngo infinite\nstop\nquit\n",
        timeout=90,
    )
    assert time.time() - t0 < 60, "go infinite to'xtamadi"
    assert out.count("bestmove") == 1, f"bestmove kutilgandi:\n{out[-400:]}"

def test_engine_answers_isready_during_search(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nposition startpos\ngo infinite\nisready\nstop\nquit\n",
        timeout=90,
    )
    assert out.count("readyok") >= 1
    assert "bestmove" in out

def test_quit_during_infinite_search_exits_cleanly(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\nposition startpos\ngo infinite\nquit\n", timeout=90)
    assert "uciok" in out

def test_ucinewgame_resets_engine(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nposition startpos moves e2e4\nucinewgame\nposition startpos\n"
        "go nodes 24\nquit\n",
    )
    mv = [x.split()[1] for x in out.splitlines() if x.startswith("bestmove")]
    assert len(mv) == 1
    assert mv[0] in _legal_uci(None, [])

def test_tree_reuse_across_moves_keeps_engine_correct(tiny_ckpt):
    moves = run_uci_steps(
        tiny_ckpt,
        [
            (["uci", "isready", "position startpos moves e2e4"], "go nodes 24"),
            (["position startpos moves e2e4 e7e5"], "go nodes 24"),
            (["position startpos moves e2e4 e7e5 g1f3"], "go nodes 24"),
            (["position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"], "go nodes 200"),
        ],
    )
    assert len(moves) == 4, f"4 ta bestmove kutilgandi: {moves}"
    assert moves[0] in _legal_uci(None, ["e2e4"])
    assert moves[1] in _legal_uci(None, ["e2e4", "e7e5"])
    assert moves[2] in _legal_uci(None, ["e2e4", "e7e5", "g1f3"])
    assert moves[3] == "a1a8", f"daraxt qayta ishlatilgandan keyin mat-1 topilmadi: {moves}"

def test_movetime_zero_still_returns_legal_move(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\nposition startpos\ngo movetime 0\nquit\n")
    mv = [x.split()[1] for x in out.splitlines() if x.startswith("bestmove")]
    assert mv and mv[0] != "(none)", f"legal yurish qaytmadi:\n{out[-300:]}"
    assert mv[0] in _legal_uci(None, [])

@pytest.mark.parametrize("cmd", [
    "go movetime 0", "go movetime 1", "go nodes 0", "go nodes 1",
    "go wtime 0 btime 0", "go wtime 1 btime 1",
])
def test_all_go_variants_return_legal_move(tiny_ckpt, cmd):
    out = run_uci(tiny_ckpt, f"uci\nposition startpos\n{cmd}\nquit\n")
    mv = [x.split()[1] for x in out.splitlines() if x.startswith("bestmove")]
    assert mv and mv[0] in _legal_uci(None, []), f"{cmd}: {mv}"

def test_repeated_identical_position_still_answers(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nposition startpos moves e2e4\ngo nodes 24\n"
        "position startpos moves e2e4\ngo nodes 24\nquit\n",
    )
    mv = [x.split()[1] for x in out.splitlines() if x.startswith("bestmove")]
    assert len(mv) == 2
    legal = _legal_uci(None, ["e2e4"])
    assert all(m in legal for m in mv)

MANY_MATES = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"

@pytest.mark.parametrize("sims", [60, 300])
def test_engine_completes_search_with_terminal_children(tiny_ckpt, sims):
    from play import Engine, build_evaluator
    engine = Engine(build_evaluator(tiny_ckpt, None, "cpu"), sims=sims,
                    c_puct=1.6, fpu=0.2, leaves_per_wave=1)
    engine.set_position(MANY_MATES, [])
    mv = engine.search(sims, None)
    visits = sum(v for _, v in engine.searcher.root_visits())
    assert engine.searcher.is_done(), "qidiruv tugamadi"
    assert visits >= sims, f"{sims} sims so'raldi, {visits} ziyorat bajarildi"
    assert mv in _legal_uci(MANY_MATES, [])

def test_engine_finds_mate_when_search_is_complete(tiny_ckpt):
    import chess
    from play import Engine, build_evaluator
    engine = Engine(build_evaluator(tiny_ckpt, None, "cpu"), sims=800,
                    c_puct=1.6, fpu=0.2, leaves_per_wave=1)
    engine.set_position(MANY_MATES, [])
    mv = engine.search(800, None)
    b = chess.Board(MANY_MATES)
    b.push(chess.Move.from_uci(mv))
    assert b.is_checkmate(), f"to'liq qidiruv matni topmadi: {mv}"

def test_engine_still_respects_stop_and_deadline(tiny_ckpt):
    import time
    from play import Engine, build_evaluator
    engine = Engine(build_evaluator(tiny_ckpt, None, "cpu"), sims=10_000_000,
                    c_puct=1.6, fpu=0.2, leaves_per_wave=4)
    engine.set_position(MANY_MATES, [])
    t0 = time.time()
    mv = engine.search(10_000_000, deadline=time.time() + 1.0)
    elapsed = time.time() - t0
    assert elapsed < 30.0, f"muddat hurmat qilinmadi ({elapsed:.1f}s)"
    assert mv in _legal_uci(MANY_MATES, [])

def test_build_evaluator_requires_a_model():
    from play import build_evaluator
    with pytest.raises(SystemExit, match="Model ko'rsatilmadi"):
        build_evaluator(None, None, "cpu")

def test_engine_returns_none_in_terminal_position(tiny_ckpt):
    from play import Engine, build_evaluator
    e = Engine(build_evaluator(tiny_ckpt, None, "cpu"), sims=24, c_puct=1.6,
               fpu=0.2, leaves_per_wave=2)
    e.set_position("k7/8/1Q6/2K5/8/8/8/8 b - - 0 1", [])
    assert e.search(24, None) == "(none)"

def test_send_info_survives_nonfinite_root_value(tiny_ckpt, capsys):
    from play import Engine, build_evaluator
    class NaNSearcher:
        def root_q(self):
            return float("nan")
        def root_visits(self):
            return [(0, 3), (1, 5)]
        def best_move(self):
            return "e2e4"
    e = Engine(build_evaluator(tiny_ckpt, None, "cpu"), sims=8, c_puct=1.6,
               fpu=0.2, leaves_per_wave=2)
    e.searcher = NaNSearcher()
    e._send_info(__import__("time").time())
    out = capsys.readouterr().out
    assert "score cp 0" in out, out
    assert "nodes 8" in out
    assert "pv e2e4" in out

def test_search_runner_reports_evaluator_failure(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nposition fen 8/8/8/8/8/8/8/8 w - - 0 1\ngo nodes 24\nquit\n",
    )
    assert "pozitsiya xatosi" in out
    assert "bestmove" in out

def test_setoption_nodes_changes_default(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nsetoption name Nodes value 7\nposition startpos\ngo\nquit\n",
    )
    assert "bestmove" in out
    assert "uciok" in out

def test_setoption_ignores_bad_value(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nsetoption name Nodes value abc\nposition startpos\ngo nodes 12\nquit\n",
    )
    assert "bestmove" in out

def test_unknown_command_and_blank_lines_are_tolerated(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\n\n\nsalom\nposition startpos\ngo nodes 12\nquit\n")
    assert "noma'lum buyruq" in out
    assert "bestmove" in out

def test_malformed_go_arguments_do_not_crash(tiny_ckpt):
    out = run_uci(
        tiny_ckpt,
        "uci\nposition startpos\n"
        "go movetime\ngo nodes\ngo wtime abc btime abc\n"
        "go nodes 12\nquit\n",
    )
    assert out.count("bestmove") >= 1
    assert "Traceback" not in out

def test_search_runner_reports_exception_from_search():
    from play import SearchRunner
    class BrokenEngine:
        def stop(self):
            pass
        def clear_stop(self):
            pass
        def search(self, sims, deadline):
            raise RuntimeError("baholovchi yiqildi")
    runner = SearchRunner(BrokenEngine())
    runner.start(10, None)
    runner.finish()
    assert runner.thread is None

def test_search_runner_warns_when_thread_will_not_stop(capsys):
    import threading
    import time as _time
    from play import SearchRunner
    release = threading.Event()
    class StuckEngine:
        def stop(self):
            pass
        def clear_stop(self):
            pass
        def search(self, sims, deadline):
            release.wait(30)
            return "e2e4"
    runner = SearchRunner(StuckEngine())
    runner.start(10, None)
    _time.sleep(0.05)
    assert runner.is_busy()
    runner.finish(timeout=0.1)
    out = capsys.readouterr().out
    assert "to'xtamadi" in out, out
    assert runner.thread is not None, "to'xtamagan oqim None qilib tashlandi"
    release.set()
    runner.thread.join(30)

def test_search_stops_after_too_many_empty_waves(tiny_ckpt, monkeypatch):
    from play import Engine, build_evaluator
    e = Engine(build_evaluator(tiny_ckpt, None, "cpu"), sims=50, c_puct=1.6,
               fpu=0.2, leaves_per_wave=1)
    e.set_position(None, [])
    import numpy as np
    class NeverProgress:
        def set_sims(self, n):
            pass
        def is_done(self):
            return False
        def collect(self):
            return np.zeros((0, 1), dtype=np.float32)
        def root_visits(self):
            return [(0, 1)]
        def root_q(self):
            return 0.0
        def best_move(self):
            return "e2e4"
    e.searcher = NeverProgress()
    mv = e.search(5, None)
    assert mv == "e2e4"

def test_go_nodes_rejects_negative_without_losing_the_move(tiny_ckpt):
    out = run_uci(tiny_ckpt, "uci\nposition startpos\ngo nodes -5\nquit\n")
    assert "bestmove" in out
    line = [x for x in out.splitlines() if x.startswith("bestmove")][0]
    assert line.split()[1] != "(none)", "manfiy nodes yurishni yo'qotmasligi kerak"
