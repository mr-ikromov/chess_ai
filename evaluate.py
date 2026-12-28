from __future__ import annotations

import os
import re
import sys
import math
import time
import queue
import random
import shutil
import argparse
import threading
import subprocess
import numpy as np
import chess_engine_rs as rs
from typing import NamedTuple
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

EvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
OPENINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "openings.txt")
Z95 = 1.96
EXAM = (("KQ-K", "Q", ""), ("KR-K", "R", ""), ("KP-K", "P", ""), ("KQ-KR", "Q", "R"),
        ("KBB-K", "BB", ""), ("KBN-K", "BN", ""))

def elo_diff(score: float) -> float:
    s = min(max(score, 1e-4), 1.0 - 1e-4)
    return -400.0 * math.log10(1.0 / s - 1.0)

def score_interval(pair_scores: list[float]) -> tuple[float, float, float]:
    n = len(pair_scores)
    if n == 0:
        raise ValueError("juftlik yo'q")
    m = sum(pair_scores) / n
    var = sum((p - m) ** 2 for p in pair_scores) / max(n - 1, 1)
    n_eff = n if var <= 0.0 or m in (0.0, 1.0) else min(m * (1 - m) * n / var, 4.0 * n)
    z2 = Z95 * Z95
    c = (m + z2 / (2 * n_eff)) / (1 + z2 / n_eff)
    h = Z95 * math.sqrt(m * (1 - m) / n_eff + z2 / (4 * n_eff * n_eff)) / (1 + z2 / n_eff)
    return m, max(0.0, min(m, c - h)), min(1.0, max(m, c + h))

class MatchResult(NamedTuple):
    name: str
    wins: int
    draws: int
    losses: int
    capped: int
    pairs: list[float]
    seconds: float

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def interval(self) -> tuple[float, float, float]:
        return score_interval(self.pairs)

    def line(self) -> str:
        m, lo, hi = self.interval
        cap = f" | {self.capped} o'yin uzunlikdan uzildi" if self.capped else ""
        if m <= 0.0:
            diff = f"{elo_diff(hi):+.0f} dan past"
        elif m >= 1.0:
            diff = f"{elo_diff(lo):+.0f} dan yuqori"
        else:
            diff = f"{elo_diff(m):+.0f} [{elo_diff(lo):+.0f}..{elo_diff(hi):+.0f}]"
        return (f"{self.name:<26} {m:6.1%} [{lo:.1%}..{hi:.1%}] "
                f"+{self.wins} ={self.draws} -{self.losses} | ELO farqi {diff}"
                f" | {self.seconds:.0f}s{cap}")

class EloFit(NamedTuple):
    elo: float | None
    low: float | None
    high: float | None

    def __str__(self) -> str:
        if self.elo is not None:
            return f"{self.elo:.0f} [{self.low:.0f}..{self.high:.0f}]"
        if self.high is not None:
            return f"{self.high:.0f} dan past"
        if self.low is not None:
            return f"{self.low:.0f} dan yuqori"
        return "noma'lum"

def fit_elo(results: list[tuple[float, list[float]]]) -> EloFit:
    results = [(e, p) for e, p in results if p]
    if not results:
        return EloFit(None, None, None)
    total = sum(sum(p) for _, p in results)
    n = sum(len(p) for _, p in results)
    if total <= 0.0:
        return EloFit(None, None, min(e + elo_diff(score_interval(p)[2]) for e, p in results))
    if total >= n:
        return EloFit(None, max(e + elo_diff(score_interval(p)[1]) for e, p in results), None)
    def expected(theta: float, opp: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((opp - theta) / 400.0))
    lo, hi = -3000.0, 7000.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if sum(len(p) * expected(mid, e) for e, p in results) < total:
            lo = mid
        else:
            hi = mid
    theta = (lo + hi) / 2
    k = math.log(10.0) / 400.0
    info = sum(len(p) * expected(theta, e) * (1 - expected(theta, e)) for e, p in results) * k * k
    half = Z95 / math.sqrt(max(info, 1e-12))
    return EloFit(theta, theta - half, theta + half)

def find_stockfish(path: str | None = None) -> str | None:
    for c in (path, "stockfish", "/usr/games/stockfish", "/usr/local/bin/stockfish"):
        if c and (found := shutil.which(c)):
            return found
    return None

class UciEngine:
    def __init__(self, path: str, options: dict[str, object], timeout: float = 60.0) -> None:
        self.timeout = timeout
        self.proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self._send("uci")
        self.name = next((ln[len("id name "):] for ln in self._until("uciok") if ln.startswith("id name ")), "?")
        for k, v in options.items():
            self._send(f"setoption name {k} value {v}")
        self._send("isready")
        self._until("readyok")

    def _reader(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line.strip())
        self._lines.put(None)

    def _send(self, cmd: str) -> None:
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _until(self, token: str) -> list[str]:
        out = []
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                raise RuntimeError(f"shaxmat dvigateli {self.timeout:.0f}s javob bermadi") from None
            if line is None:
                raise RuntimeError("shaxmat dvigateli kutilmaganda to'xtadi")
            out.append(line)
            if line.startswith(token):
                return out

    def go(self, fen: str | None, moves: list[str], limit: str) -> list[str]:
        pos = f"fen {fen}" if fen else "startpos"
        self._send(f"position {pos}" + (" moves " + " ".join(moves) if moves else ""))
        self._send(f"go {limit}")
        return self._until("bestmove")

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(5)
        except Exception:
            self.proc.kill()
            self.proc.wait()

class Player:
    name = "?"
    elo: float | None = None

    def play(self, games: rs.MatchGames, idx: list[int]) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None

class InstantPlayer(Player):
    def __init__(self, eval_fn: EvalFn, name: str = "darrov") -> None:
        self.eval_fn = eval_fn
        self.name = name

    def play(self, games, idx) -> None:
        logits, _ = self.eval_fn(games.encode(idx))
        games.apply_policy(idx, np.ascontiguousarray(logits, dtype=np.float32))

class SearchPlayer(Player):
    def __init__(self, eval_fn: EvalFn, sims: int, c_puct: float = 1.6, fpu: float = 0.2,
        leaves_per_wave: int = 8) -> None:
        if sims < 1:
            raise ValueError(f"sims kamida 1 bo'lishi kerak ({sims})")
        self.eval_fn = eval_fn
        self.sims = sims
        self.name = f"sims={sims}"
        self._kw = {"sims": sims, "c_puct": c_puct, "fpu": fpu, "leaves_per_wave": leaves_per_wave}
        self._searchers: dict[int, rs.Searcher] = {}

    def play(self, games, idx) -> None:
        active = []
        for i in idx:
            s = self._searchers.get(i)
            if s is None:
                s = self._searchers[i] = rs.Searcher(**self._kw)
            s.set_position(games.start(i), games.moves(i))
            active.append(s)
        idle = 0
        while active := [s for s in active if not s.is_done()]:
            xs = [s.collect() for s in active]
            sizes = [len(x) for x in xs]
            if not any(sizes):
                idle += 1
                if idle > 4 * self.sims + 1000:
                    raise RuntimeError("qidiruv oldinga siljimayapti")
                continue
            idle = 0
            logits, values = self.eval_fn(np.concatenate([x for x in xs if len(x)]))
            at = 0
            for s, n in zip(active, sizes, strict=True):
                if n:
                    s.apply(np.ascontiguousarray(logits[at:at + n], dtype=np.float32),
                    np.ascontiguousarray(values[at:at + n], dtype=np.float32))
                    at += n
        for i in idx:
            mv = self._searchers[i].best_move()
            if mv is None:
                raise RuntimeError(f"qidiruv yurish bermadi: {games.fen(i)}")
            games.apply_uci(i, mv)

class RandomPlayer(Player):
    name = "tasodifiy"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def play(self, games, idx) -> None:
        games.apply_random(idx, self.seed)

class StockfishPlayer(Player):
    def __init__(self, path: str, elo: int | None = None, nodes: int = 20000,
        label: str | None = None, workers: int | None = None) -> None:
        opts: dict[str, object] = {"Threads": 1, "Hash": 16}
        if elo is not None:
            opts |= {"UCI_LimitStrength": "true", "UCI_Elo": elo}
        self.elo = elo
        self.name = f"Stockfish {elo}" if elo is not None else f"Stockfish to'liq, {nodes} tugun"
        self.name = label or self.name
        self.nodes = nodes
        n = workers or max(1, min(8, (os.cpu_count() or 1)))
        self._pool = ThreadPoolExecutor(n)
        self._free: queue.Queue[UciEngine] = queue.Queue()
        self._all = [UciEngine(path, opts) for _ in range(n)]
        for e in self._all:
            self._free.put(e)

    def _one(self, fen, moves) -> str:
        e = self._free.get()
        try:
            return e.go(fen, moves, f"nodes {self.nodes}")[-1].split()[1]
        finally:
            self._free.put(e)

    def play(self, games, idx) -> None:
        jobs = [(games.start(i), games.moves(i)) for i in idx]
        for i, mv in zip(idx, self._pool.map(lambda j: self._one(*j), jobs), strict=True):
            games.apply_uci(i, mv)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for e in self._all:
            e.close()

def check_opponent(spec: str) -> tuple[str, int]:
    if spec == "tasodifiy":
        return "tasodifiy", 0
    m = re.fullmatch(r"sf(\d+)|sf-nodes(\d+)", spec)
    if not m:
        raise ValueError(f"noma'lum raqib: {spec!r} (tasodifiy, sf1320, sf-nodes1000)")
    if m[1]:
        if not 1320 <= int(m[1]) <= 3190:
            raise ValueError(f"Stockfish darajasi 1320..3190 bo'lishi kerak ({m[1]})")
        return "elo", int(m[1])
    return "nodes", max(1, int(m[2]))

def make_opponent(spec: str, stockfish: str | None, seed: int = 0) -> Player:
    kind, value = check_opponent(spec)
    if kind == "tasodifiy":
        return RandomPlayer(seed)
    path = find_stockfish(stockfish)
    if path is None:
        raise FileNotFoundError("Stockfish topilmadi. Yechim: apt-get install -y stockfish")
    if kind == "nodes":
        return StockfishPlayer(path, nodes=value)
    return StockfishPlayer(path, elo=value, nodes=2000 if value <= 1700 else 20000)

def load_openings(path: str = OPENINGS_PATH) -> list[list[str]]:
    with open(path, encoding="utf-8") as f:
        out = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    if not out:
        raise ValueError(f"debyut fayli bo'sh: {path}")
    return out

def play_match(a: Player, b: Player, n_games: int, openings: list[list[str]], seed: int = 0,
    parallel: int = 64) -> MatchResult:
    if n_games < 2:
        raise ValueError(f"o'yin soni kamida 2 bo'lishi kerak ({n_games})")
    n_pairs = (n_games + 1) // 2
    order = random.Random(seed).sample(range(len(openings)), len(openings))
    picks = [openings[order[k % len(order)]] for k in range(n_pairs)]
    t0 = time.time()
    score = [0.0] * (2 * n_pairs)
    tally = [0, 0, 0]
    capped = 0
    for lo in range(0, n_pairs, max(1, parallel // 2)):
        chunk = range(lo, min(n_pairs, lo + max(1, parallel // 2)))
        ids = [2 * k + c for k in chunk for c in (0, 1)]
        games = rs.MatchGames([(None, picks[g // 2]) for g in ids])
        for p in (a, b):
            if isinstance(p, SearchPlayer):
                p._searchers.clear()
        live = list(range(len(ids)))
        while live:
            side: dict[bool, list[int]] = {True: [], False: []}
            for i in live:
                a_white = ids[i] % 2 == 0
                side[(games.player(i) == 1) == a_white].append(i)
            if side[True]:
                a.play(games, side[True])
            if side[False]:
                b.play(games, side[False])
            live = [i for i in live if games.winner(i) is None]
        for i, g in enumerate(ids):
            w = games.winner(i)
            mine = w if g % 2 == 0 else -w
            score[g] = (mine + 1) / 2
            tally[1 - mine] += 1
            capped += games.hit_ply_cap(i)
    pairs = [(score[2 * k] + score[2 * k + 1]) / 2 for k in range(n_pairs)]
    return MatchResult(f"{a.name} vs {b.name}", tally[0], tally[1], tally[2], capped, pairs, time.time() - t0)

def endgame_exam(eval_fn: EvalFn, tb: rs.Tablebase, n: int = 40, seed: int = 1,
    player: Player | None = None) -> dict[str, tuple[int, int]]:
    out = {}
    player = player or InstantPlayer(eval_fn)
    for name, white, black in EXAM:
        fens = tb.sample_wins(white, black, n, seed)
        if not fens:
            continue
        games = rs.MatchGames([(f, []) for f in fens])
        live = list(range(len(fens)))
        while live:
            mine = [i for i in live if games.player(i) == 1]
            theirs = [i for i in live if games.player(i) == -1]
            if mine:
                player.play(games, mine)
            if theirs:
                games.apply_tablebase(theirs, tb)
            live = [i for i in live if games.winner(i) is None]
        out[name] = (sum(games.winner(i) == 1 for i in range(len(fens))), len(fens))
    return out

class Report(NamedTuple):
    matches: list[MatchResult]
    elo: dict[str, EloFit]
    exam: dict[str, tuple[int, int]]

def measure(eval_fn: EvalFn, opponents: list[str], n_games: int, sims: tuple[int, ...] = (0,),
    stockfish: str | None = None, tb: rs.Tablebase | None = None, seed: int = 0,
    openings: list[list[str]] | None = None,
    log: Callable[[str], None] = print) -> Report:
    openings = openings or load_openings()
    matches, elo, exam = [], {}, {}
    for s in sims:
        me = InstantPlayer(eval_fn) if s == 0 else SearchPlayer(eval_fn, s)
        rated = []
        for spec in opponents:
            opp = make_opponent(spec, stockfish, seed)
            try:
                r = play_match(me, opp, n_games, openings, seed)
            finally:
                opp.close()
            matches.append(r)
            log("        " + r.line())
            if opp.elo is not None:
                rated.append((opp.elo, r.pairs))
        if rated:
            elo[me.name] = fit_elo(rated)
            log(f"        kuch ({me.name}), Stockfish shkalasida: {elo[me.name]}")
    if tb is not None:
        exam = endgame_exam(eval_fn, tb)
        log("        endshpil imtihoni (darrov): "
            + " | ".join(f"{k} {w}/{n}" for k, (w, n) in exam.items()))
    return Report(matches, elo, exam)

def build_openings(stockfish: str, n: int, plies: int = 8, seed: int = 1, margin: int = 35,
    max_cp: int = 60) -> list[list[str]]:
    rng = random.Random(seed)
    e = UciEngine(stockfish, {"Threads": 1, "Hash": 64, "MultiPV": 6})
    out: dict[str, list[str]] = {}
    try:
        for _ in range(50 * n):
            if len(out) >= n:
                break
            moves: list[str] = []
            top = 0
            for _ply in range(plies):
                cand: dict[int, tuple[int, str]] = {}
                for ln in e.go(None, moves, "nodes 6000"):
                    m = re.search(r" multipv (\d+) .*score cp (-?\d+) .* pv (\S+)", ln)
                    if m:
                        cand[int(m[1])] = (int(m[2]), m[3])
                if not cand:
                    break
                top = cand[1][0]
                moves.append(rng.choice([mv for cp, mv in cand.values() if top - cp <= margin]))
            if len(moves) == plies and abs(top) <= max_cp:
                g = rs.MatchGames([(None, moves)])
                out.setdefault(" ".join(g.fen(0).split()[:4]), moves)
    finally:
        e.close()
    return list(out.values())

def main() -> None:
    p = argparse.ArgumentParser(description="Model kuchini Stockfish'ga qarshi o'lchash")
    p.add_argument("--ckpt", help="PyTorch checkpoint")
    p.add_argument("--onnx", help="ONNX model (tayyor model fayli)")
    p.add_argument("--opponents", nargs="+", default=["tasodifiy", "sf1320", "sf1700"])
    p.add_argument("--games", type=int, default=100, help="har raqibga o'yin soni")
    p.add_argument("--sims", type=int, nargs="+", default=[0], help="0 = darrov yurish")
    p.add_argument("--stockfish")
    p.add_argument("--tablebase", help="berilsa, endshpil imtihoni ham o'tkaziladi")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--make-openings", type=int, metavar="N", help="debyut faylini yaratish")
    args = p.parse_args()
    if args.make_openings:
        path = find_stockfish(args.stockfish) or sys.exit("Stockfish topilmadi")
        ops = build_openings(path, args.make_openings)
        os.makedirs(os.path.dirname(OPENINGS_PATH), exist_ok=True)
        with open(OPENINGS_PATH, "w", encoding="utf-8") as f:
            f.write("# Muvozanatli debyutlar (UCI yurishlar). Yaratish: evaluate.py --make-openings\n")
            f.writelines(" ".join(o) + "\n" for o in ops)
        print(f"{len(ops)} debyut -> {OPENINGS_PATH}")
        return
    if bool(args.ckpt) == bool(args.onnx):
        p.error("--ckpt yoki --onnx dan bittasini bering")
    import torch
    from play import build_evaluator
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ev = build_evaluator(args.ckpt, args.onnx, device)
    tb = rs.Tablebase.load(args.tablebase) if args.tablebase else None
    measure(ev, args.opponents, args.games, tuple(args.sims), args.stockfish, tb, args.seed)

if __name__ == "__main__":
    main()
