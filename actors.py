from __future__ import annotations

import os
import glob
import json
import time
import torch
import argparse
import chess_engine_rs as rs
from config import resolve_precision
from selfplay import _COUNTERS, SelfPlay, SelfPlayStats

COUNTER_NAMES = tuple(name for name, _ in _COUNTERS)

def publish_model(directory: str, net: torch.nn.Module, selfplay: dict, version: int) -> None:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "model.pt")
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save({"model": state, "hparams": net.hparams, "selfplay": selfplay, "version": version}, path + ".tmp")
    os.replace(path + ".tmp", path)

def _write_json(path: str, data: dict) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)

class ActorInbox:
    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.seen: set[str] = set()

    def collect(self, replay: rs.Replay, min_games: int, timeout: float = 3600.0,
        poll: float = 2.0) -> tuple[int, SelfPlayStats]:
        totals = dict.fromkeys(COUNTER_NAMES, 0)
        games = n_new = 0
        deadline = time.time() + timeout
        while True:
            for path in sorted(glob.glob(os.path.join(self.directory, "games", "*", "*.json"))):
                if path in self.seen:
                    continue
                with open(path) as f:
                    note = json.load(f)
                folder = os.path.dirname(path)
                for chunk in note["chunks"]:
                    n_new += replay.ingest(os.path.join(folder, chunk))
                for name in COUNTER_NAMES:
                    totals[name] += note["counters"][name]
                games += note["games"]
                self.seen.add(path)
            if games >= min_games:
                return n_new, SelfPlayStats(totals, games, None, 0.0, float("nan"))
            if time.time() > deadline:
                raise TimeoutError(
                    f"{timeout:.0f} s ichida aktyorlardan {min_games} o'yin kelmadi "
                    f"({games} keldi). Aktyorlar ishlayaptimi: {self.directory}/games")
            time.sleep(poll)

def _load(path: str):
    from network import ChessNet
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = ChessNet(**ck["hparams"])
    net.load_state_dict(ck["model"])
    return net.eval(), ck["selfplay"], ck["version"]

def run_actor(directory: str, actor_id: int, device: str = "cpu", tablebase: str | None = None,
    hours: float = 1e9, games_per_chunk: int = 8, max_chunks: int | None = None,
    wait: float = 600.0, precision: str = "auto") -> int:
    from evaluate import load_openings
    from inference import TorchEvaluator
    model = os.path.join(directory, "model.pt")
    out = os.path.join(directory, "games", f"a{actor_id}")
    os.makedirs(out, exist_ok=True)
    stop = os.path.join(directory, "STOP")
    deadline = time.time() + wait
    while not os.path.exists(model):
        if os.path.exists(stop) or time.time() > deadline:
            return 0
        time.sleep(1.0)
    net, cfg, version = _load(model)
    stamp = os.stat(model).st_mtime_ns
    cuda = device.startswith("cuda")
    use_amp, dtype = resolve_precision(precision, device)
    ev = TorchEvaluator(net, device, use_amp=use_amp, amp_dtype=dtype)
    tb = rs.Tablebase.load(tablebase) if tablebase else None
    sp = SelfPlay(ev, **cfg, seed=1_000_003 * (actor_id + 1), openings=load_openings(),
    tablebase=tb, continuous=True, streams=2 if cuda else 1)
    replay = rs.Replay(2_000_000)
    done = len(glob.glob(os.path.join(out, "*.json")))
    written, t_end = 0, time.time() + hours * 3600
    while time.time() < t_end and not os.path.exists(stop):
        if max_chunks is not None and written >= max_chunks:
            break
        try:
            now = os.stat(model).st_mtime_ns
            if now != stamp:
                fresh, cfg, version = _load(model)
                ev.net.load_state_dict(fresh.state_dict())
                stamp = now
                sp.sims, sp.resign_threshold = cfg["sims"], cfg["resign_threshold"]
                sp.temp_endgame = cfg["temp_endgame"]
        except (OSError, RuntimeError, EOFError) as e:
            print(f"[aktyor {actor_id}] model hali o'qilmadi ({e}); eskisi bilan davom etiladi")
        n, st = sp.play_games(games_per_chunk, replay, show_progress=False)
        before = set(os.listdir(out))
        replay.save(out, actor_id)
        chunks = sorted(f for f in set(os.listdir(out)) - before if f.endswith(".chunk"))
        done += 1
        _write_json(os.path.join(out, f"{done:08d}.json"), {
            "chunks": chunks, "positions": n, "games": st.games, "version": version,
            "counters": {name: getattr(st, name) for name in COUNTER_NAMES},
        })
        written += 1
    return written

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="o'quvchi bilan umumiy papka")
    p.add_argument("--id", type=int, required=True, help="aktyor raqami (har aktyorda boshqa)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tablebase", default=None)
    p.add_argument("--hours", type=float, default=1e9)
    p.add_argument("--games-per-chunk", type=int, default=8)
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    a = p.parse_args()
    n = run_actor(a.dir, a.id, a.device, a.tablebase, a.hours, a.games_per_chunk, wait=1e9, precision=a.precision)
    print(f"[aktyor {a.id}] {n} bo'lak yozildi")

if __name__ == "__main__":
    main()
