from __future__ import annotations

import sys
import time
import argparse
import threading
import contextlib
import numpy as np
import chess_engine_rs as rs

ENGINE_NAME = "AlphaZero-Chess"
ENGINE_AUTHOR = "chess_ai"

def build_evaluator(ckpt: str | None, onnx: str | None, device: str):
    if onnx:
        from inference import OnnxEvaluator
        return OnnxEvaluator(onnx, prefer_gpu=device.startswith("cuda"))
    if ckpt:
        from inference import TorchEvaluator, build_network_from_ckpt
        net, _ = build_network_from_ckpt(ckpt)
        return TorchEvaluator(net, device=device)
    raise SystemExit("Model ko'rsatilmadi: --ckpt yoki --onnx bering")

class Engine:
    def __init__(self, eval_fn, sims: int, c_puct: float, fpu: float, leaves_per_wave: int) -> None:
        self.eval_fn = eval_fn
        self.default_sims = sims
        self.searcher = rs.Searcher(sims=sims, c_puct=c_puct, fpu=fpu, leaves_per_wave=leaves_per_wave)
        self.action_size = rs.action_size()
        self.fen: str | None = None
        self.moves: list[str] = []
        self._stop = threading.Event()

    def new_game(self) -> None:
        self.searcher.new_game()
        self.set_position(None, [])

    def set_position(self, fen: str | None, moves: list[str]) -> None:
        self.searcher.set_position(fen, moves)
        self.fen = fen
        self.moves = list(moves)

    def stop(self) -> None:
        self._stop.set()

    def clear_stop(self) -> None:
        self._stop.clear()

    def search(self, sims: int | None = None, deadline: float | None = None) -> str:
        self.searcher.set_sims(sims if sims is not None else self.default_sims)
        t0 = time.time()
        last_info = 0.0
        first = True
        empty_waves = 0
        max_empty = max(1000, 4 * (sims if sims is not None else self.default_sims))
        while not self.searcher.is_done():
            if not first:
                if self._stop.is_set():
                    break
                if deadline is not None and time.time() >= deadline:
                    break
            x = self.searcher.collect()
            if x.shape[0] == 0:
                first = False
                empty_waves += 1
                if empty_waves > max_empty:
                    break
                continue
            logits, values = self.eval_fn(x)
            self.searcher.apply(
                np.ascontiguousarray(logits, dtype=np.float32),
                np.ascontiguousarray(values, dtype=np.float32),
            )
            first = False
            now = time.time()
            if now - last_info >= 0.5:
                last_info = now
                self._send_info(t0)
        self._send_info(t0)
        mv = self.searcher.best_move()
        return mv if mv else "(none)"

    def _send_info(self, t0: float) -> None:
        visits = self.searcher.root_visits()
        nodes = sum(v for _, v in visits)
        elapsed = max(time.time() - t0, 1e-6)
        q = self.searcher.root_q()
        if not np.isfinite(q):
            q = 0.0
        p = min(max((q + 1.0) / 2.0, 1e-4), 1 - 1e-4)
        cp = int(-400.0 * np.log10(1.0 / p - 1.0))
        best = self.searcher.best_move()
        line = (f"info depth 1 score cp {cp} nodes {nodes} "
        f"nps {int(nodes / elapsed)} time {int(elapsed * 1000)}")
        if best:
            line += f" pv {best}"
        _out(line)

def _out(s: str) -> None:
    sys.stdout.write(s + "\n")
    sys.stdout.flush()

def _movetime_from_clock(tokens: list[str], white_to_move: bool) -> float | None:
    kv = {}
    for i in range(0, len(tokens) - 1):
        if tokens[i] in ("wtime", "btime", "winc", "binc", "movestogo"):
            with contextlib.suppress(ValueError):
                kv[tokens[i]] = int(tokens[i + 1])
    my_time = kv.get("wtime" if white_to_move else "btime")
    if my_time is None:
        return None
    inc = kv.get("winc" if white_to_move else "binc", 0)
    movestogo = kv.get("movestogo", 30)
    budget = my_time / max(movestogo, 1) + inc * 0.8
    return max(min(budget, my_time * 0.5), 10) / 1000.0

class SearchRunner:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.thread: threading.Thread | None = None

    def is_busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, sims: int | None, deadline: float | None) -> None:
        self.finish()
        self.engine.clear_stop()
        def run() -> None:
            try:
                _out(f"bestmove {self.engine.search(sims, deadline)}")
            except Exception as e:
                _out(f"info string qidiruv xatosi: {e}")
                _out("bestmove (none)")
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def finish(self, timeout: float = 60.0) -> None:
        if self.is_busy():
            self.engine.stop()
            self.thread.join(timeout)
            if self.thread.is_alive():
                _out("info string OGOHLANTIRISH: qidiruv oqimi to'xtamadi")
                return
        self.thread = None

def uci_loop(engine: Engine) -> None:
    runner = SearchRunner(engine)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        cmd = tokens[0]
        if cmd == "uci":
            _out(f"id name {ENGINE_NAME}")
            _out(f"id author {ENGINE_AUTHOR}")
            _out(f"option name Nodes type spin default {engine.default_sims} min 1 max 10000000")
            _out("uciok")
        elif cmd == "isready":
            _out("readyok")
        elif cmd == "ucinewgame":
            runner.finish()
            engine.new_game()
        elif cmd == "setoption":
            if len(tokens) >= 5 and tokens[2].lower() == "nodes":
                with contextlib.suppress(ValueError):
                    engine.default_sims = max(1, int(tokens[4]))
        elif cmd == "position":
            fen = None
            moves: list[str] = []
            if "moves" in tokens:
                mi = tokens.index("moves")
                moves = tokens[mi + 1:]
                head = tokens[:mi]
            else:
                head = tokens
            if len(head) > 1 and head[1] == "fen":
                fen = " ".join(head[2:])
            runner.finish()
            try:
                engine.set_position(fen, moves)
            except ValueError as e:
                _out(f"info string pozitsiya xatosi: {e}")
        elif cmd == "go":
            runner.finish()
            sims = None
            deadline = None
            if "nodes" in tokens:
                with contextlib.suppress(ValueError, IndexError):
                    sims = max(1, int(tokens[tokens.index("nodes") + 1]))
            if "movetime" in tokens:
                try:
                    deadline = time.time() + int(tokens[tokens.index("movetime") + 1]) / 1000.0
                    sims = sims or 10_000_000
                except (ValueError, IndexError):
                    pass
            elif "infinite" in tokens:
                sims = 10_000_000
            elif "wtime" in tokens or "btime" in tokens:
                white_to_move = engine.searcher.fen().split()[1] == "w"
                budget = _movetime_from_clock(tokens, white_to_move)
                if budget is not None:
                    deadline = time.time() + budget
                    sims = sims or 10_000_000
            runner.start(sims, deadline)
        elif cmd == "stop":
            runner.finish()
        elif cmd in ("quit", "exit"):
            runner.finish()
            return
        else:
            _out(f"info string noma'lum buyruq: {cmd}")

def main() -> None:
    p = argparse.ArgumentParser(description="AlphaZero shaxmat dvigateli (UCI)")
    p.add_argument("--ckpt", type=str, default=None, help="PyTorch checkpoint (best.pt)")
    p.add_argument("--onnx", type=str, default=None, help="ONNX model (best.onnx)")
    p.add_argument("--device", default="cpu", help="cpu yoki cuda")
    p.add_argument("--sims", type=int, default=800, help="Yurish uchun MCTS simulyatsiyasi")
    p.add_argument("--c-puct", type=float, default=1.6)
    p.add_argument("--fpu", type=float, default=0.2)
    p.add_argument("--leaves-per-wave", type=int, default=8, help="Bir batch'dagi barglar (kattaroq = GPU'da tezroq, sifat biroz past)")
    args = p.parse_args()
    engine = Engine(build_evaluator(args.ckpt, args.onnx, args.device), sims=args.sims, c_puct=args.c_puct, fpu=args.fpu, leaves_per_wave=args.leaves_per_wave,)
    engine.set_position(None, [])
    uci_loop(engine)

if __name__ == "__main__":
    main()
