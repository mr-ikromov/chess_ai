from __future__ import annotations

import sys
import time
import threading
import numpy as np
import chess_engine_rs as rs
from collections.abc import Callable

EvalFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

ACTION_SIZE = rs.action_size()
_ENDLESS = 2**32 - 1

_COUNTERS = (
    ("white_wins", "white_wins"), ("black_wins", "black_wins"), ("draws", "draws"),
    ("total_plies", "total_plies"), ("resigned", "resigned_games"),
    ("resign_checked", "resign_checked"), ("resign_false_positives", "resign_false_positives"),
    ("tb_games", "tb_games"), ("tb_lessons", "tb_lessons"),
)

def _counters(forest) -> dict[str, int]:
    return {name: getattr(forest, attr) for name, attr in _COUNTERS}

class SelfPlayStats:
    __slots__ = (*(name for name, _ in _COUNTERS), "games", "eval_secs", "wave_fill")

    def __init__(self, forest, games: int, since: dict[str, int] | None = None, eval_secs: float = 0.0, wave_fill: float = float("nan")) -> None:
        now = forest if isinstance(forest, dict) else _counters(forest)
        for name, value in now.items():
            setattr(self, name, value - (since or {}).get(name, 0))
        self.games = games
        self.eval_secs = eval_secs
        self.wave_fill = wave_fill

    @property
    def avg_length(self) -> float:
        return self.total_plies / max(self.games, 1)

    @property
    def draw_rate(self) -> float:
        return self.draws / max(self.games, 1)

    @property
    def resign_rate(self) -> float:
        return self.resigned / max(self.games, 1)

    @property
    def resign_fp_rate(self) -> float:
        if self.resign_checked == 0:
            return float("nan")
        return self.resign_false_positives / self.resign_checked

_EMPTY_LOGITS = np.zeros((0, ACTION_SIZE), dtype=np.float32)
_EMPTY_VALUES = np.zeros(0, dtype=np.float32)

class _Run:
    def __init__(self, forests: list, n_games: int) -> None:
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error: BaseException | None = None
        self.since = [_counters(f) for f in forests]
        self.now = [dict(c) for c in self.since]
        self.started = [f.finished_games for f in forests]
        self.finished = list(self.started)
        self.goal = sum(self.started) + n_games
        self.eval_secs, self.waves, self.rows = 0.0, 0, 0

    def record(self, k: int, forest, rows: int, eval_secs: float) -> None:
        counters, finished = _counters(forest), forest.finished_games
        with self.lock:
            self.now[k], self.finished[k] = counters, finished
            if rows:
                self.eval_secs += eval_secs
                self.waves += 1
                self.rows += rows

    def done(self) -> bool:
        with self.lock:
            return sum(self.finished) >= self.goal

    def games(self) -> int:
        with self.lock:
            return sum(self.finished) - sum(self.started)

    def delta(self) -> dict[str, int]:
        with self.lock:
            return {name: sum(now[name] - since[name] for now, since in zip(self.now, self.since, strict=True)) for name in self.now[0]}

def _print_progress(run: _Run, n_games: int, secs: float) -> None:
    d = run.delta()
    done = d["white_wins"] + d["black_wins"] + d["draws"]
    sys.stdout.write(
        f"\r        self-play: {done}/{n_games} o'yin | "
        f"oq {d['white_wins']} durang {d['draws']} "
        f"qora {d['black_wins']} | taslim {d['resigned']} | "
        f"tablebase {d['tb_games']} | {secs:.0f}s"
    )
    sys.stdout.flush()

class SelfPlay:
    def __init__(
        self,
        eval_fn: EvalFn,
        n_parallel: int = 64,
        sims: int = 160,
        c_puct: float = 1.6,
        fpu: float = 0.2,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        temp_moves: int = 30,
        temp_linear: bool = False,
        temp_endgame: float = 0.0,
        opening_random_plies: int = 8,
        leaves_per_wave: int = 8,
        seed: int = 0,
        openings: list[list[str]] | None = None,
        start_fens: list[str] | None = None,
        tablebase: rs.Tablebase | None = None,
        resign_threshold: float = -1.0,
        resign_playthrough: float = 0.1,
        fast_sims: int = 0,
        full_search_prob: float = 1.0,
        forced_playout_k: float = 0.0,
        continuous: bool = False,
        streams: int = 1,
    ) -> None:
        if sims < 1:
            raise ValueError(f"sims kamida 1 bo'lishi kerak (berildi: {sims})")
        if streams < 1:
            raise ValueError(f"streams kamida 1 bo'lishi kerak (berildi: {streams})")
        if n_parallel < 1:
            raise ValueError(f"n_parallel kamida 1 bo'lishi kerak (berildi: {n_parallel})")
        if leaves_per_wave < 1:
            raise ValueError(f"leaves_per_wave kamida 1 bo'lishi kerak (berildi: {leaves_per_wave})")
        if not 0.0 <= resign_playthrough <= 1.0:
            raise ValueError(f"resign_playthrough 0..1 oralig'ida bo'lishi kerak (berildi: {resign_playthrough})")
        self.eval_fn = eval_fn
        self.n_parallel = n_parallel
        self.sims = sims
        self.c_puct = c_puct
        self.fpu = fpu
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.temp_moves = temp_moves
        self.temp_linear = temp_linear
        self.temp_endgame = temp_endgame
        self.opening_random_plies = opening_random_plies
        self.leaves_per_wave = leaves_per_wave
        self.seed = seed
        self.openings = openings
        self.start_fens = start_fens
        self.tablebase = tablebase
        self.resign_threshold = resign_threshold
        self.resign_playthrough = resign_playthrough
        if fast_sims < 0:
            raise ValueError(f"fast_sims manfiy bo'lmasligi kerak (berildi: {fast_sims})")
        if not 0.0 <= full_search_prob <= 1.0:
            raise ValueError(f"full_search_prob 0..1 oralig'ida bo'lishi kerak (berildi: {full_search_prob})")
        if forced_playout_k < 0.0:
            raise ValueError(f"forced_playout_k manfiy bo'lmasligi kerak (berildi: {forced_playout_k})")
        self.fast_sims = fast_sims
        self.full_search_prob = full_search_prob
        self.forced_playout_k = forced_playout_k
        self.continuous = continuous
        self.streams = streams if continuous else 1
        self._forests: list = []

    def play_games(self, n_games: int, replay: rs.Replay, show_progress: bool = True) -> tuple[int, SelfPlayStats]:
        if n_games < 1:
            raise ValueError(f"n_games kamida 1 bo'lishi kerak (berildi: {n_games})")
        if self.continuous:
            if not self._forests:
                self._forests = [self._new_forest(self.n_parallel, _ENDLESS, self.seed + 7919 * k) for k in range(self.streams)]
            forests = self._forests
            for forest in forests:
                forest.set_sims(self.sims)
                forest.set_resign_threshold(self.resign_threshold)
                forest.set_temp_endgame(self.temp_endgame)
        else:
            forests = [self._new_forest(min(self.n_parallel, n_games), n_games, self.seed)]
        run = _Run(forests, n_games)
        t0 = time.time()
        if len(forests) == 1:
            last_print = 0.0
            while not run.done():
                self._wave(forests[0], 0, run)
                if show_progress and time.time() - last_print >= 1.0:
                    last_print = time.time()
                    _print_progress(run, n_games, last_print - t0)
        else:
            workers = [threading.Thread(target=self._drive, args=(f, k, run), daemon=True) for k, f in enumerate(forests)]
            for w in workers:
                w.start()
            try:
                while any(w.is_alive() for w in workers):
                    for w in workers:
                        w.join(timeout=1.0)
                    if show_progress:
                        _print_progress(run, n_games, time.time() - t0)
            finally:
                run.stop.set()
                for w in workers:
                    w.join()
            if run.error is not None:
                raise run.error
        if show_progress:
            sys.stdout.write("\r" + " " * 110 + "\r")
            sys.stdout.flush()
        full_wave = self.n_parallel * min(self.leaves_per_wave, self.sims)
        fill = run.rows / (run.waves * full_wave) if run.waves else float("nan")
        eval_secs = run.eval_secs / len(forests)
        n_new = sum(replay.push_selfplay(f) for f in forests)
        return n_new, SelfPlayStats(run.delta(), run.games(), None, eval_secs, fill)

    def _drive(self, forest, k: int, run: _Run) -> None:
        try:
            while not run.stop.is_set() and not run.done():
                self._wave(forest, k, run)
        except BaseException as e:
            run.error = e
            run.stop.set()

    def _wave(self, forest, k: int, run: _Run) -> None:
        x = forest.collect()
        if x.shape[0] == 0:
            forest.apply(_EMPTY_LOGITS, _EMPTY_VALUES)
            dt = 0.0
        else:
            t_eval = time.perf_counter()
            logits, values = self.eval_fn(x)
            dt = time.perf_counter() - t_eval
            forest.apply(
                np.ascontiguousarray(logits, dtype=np.float32),
                np.ascontiguousarray(values, dtype=np.float32),
            )
        run.record(k, forest, x.shape[0], dt)

    def _new_forest(self, n_parallel: int, n_games: int, seed: int):
        forest = rs.SelfPlayForest(
            n_parallel,
            n_games,
            self.sims,
            self.c_puct,
            self.dirichlet_alpha,
            self.dirichlet_eps,
            self.temp_moves,
            self.opening_random_plies,
            self.leaves_per_wave,
            seed,
            self.temp_linear,
            self.fpu,
            self.resign_threshold,
            self.resign_playthrough,
            self.fast_sims,
            self.full_search_prob,
            self.forced_playout_k,
        )
        if self.start_fens:
            forest.set_start_fens(self.start_fens)
        elif self.openings:
            forest.set_openings(self.openings)
        if self.tablebase is not None:
            forest.set_tablebase(self.tablebase)
        if self.temp_endgame > 0.0:
            forest.set_temp_endgame(self.temp_endgame)
        return forest
