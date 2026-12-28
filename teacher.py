from __future__ import annotations

import os
import json
import time
import shutil
import struct
import argparse
import contextlib
import http.client
import urllib.error
import urllib.request
import chess_engine_rs as rs
from collections.abc import Iterator

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
CHUNK = 1_000_000
VALID = 20_000
RETRIES = 8
STATE = "ustoz.json"

HEAD = struct.Struct("<III")
HEAD_MAGIC = 0x184D2A50

def _open(source: str, at: int):
    if not source.startswith(("http://", "https://")):
        f = open(source, "rb")
        f.seek(at)
        return f, os.path.getsize(source)
    req = urllib.request.Request(source, headers={"Range": f"bytes={at}-"})
    r = urllib.request.urlopen(req, timeout=60)
    if r.status != 206:
        r.close()
        raise SystemExit("Server faylni o'rtasidan bermaydi.")
    return r, at + int(r.headers["Content-Length"])

def read_frames(source: str, at: int = 0) -> Iterator[tuple[int, bytes]]:
    fails = 0
    while True:
        try:
            f, total = _open(source, at)
            with contextlib.closing(f):
                while at < total:
                    head = f.read(HEAD.size)
                    if len(head) < HEAD.size:
                        raise OSError("ulanish erta yopildi")
                    magic, _, size = HEAD.unpack(head)
                    if magic != HEAD_MAGIC:
                        raise SystemExit(f"{source}: kutilgan formatdagi fayl emas.")
                    data = f.read(size)
                    if len(data) < size:
                        raise OSError("ulanish erta yopildi")
                    at += HEAD.size + size
                    fails = 0
                    yield at, data
            return
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:
                return
            fails += 1
            if fails > RETRIES or not source.startswith("http"):
                raise SystemExit(f"Ustoz fayli o'qilmadi: {e}") from e
            time.sleep(min(2.0**fails, 60.0))

def prepare(source: str, out: str, positions: int, valid: int = VALID, chunk: int = CHUNK) -> int:
    have = rs.count_records(out)["teacher"]
    if have >= positions:
        return have
    valid_dir, state = os.path.join(out, "valid"), os.path.join(out, STATE)
    at, held = 0, None
    if os.path.exists(state):
        with open(state, encoding="utf-8") as f:
            at = json.load(f)["bayt"]
    else:
        shutil.rmtree(valid_dir, ignore_errors=True)
        held = rs.Replay(1, teacher=valid)
    store = rs.Replay(1, teacher=2 * chunk + 1_000_000)
    store.load(out)
    stream = rs.EvalStream()
    new = bad = 0
    last = 0.0
    def save() -> None:
        nonlocal have, new
        with open(state + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"bayt": at}, f)
        os.replace(state + ".tmp", state)
        store.save(out)
        have, new = have + new, 0
    os.makedirs(out, exist_ok=True)
    for frame_end, data in read_frames(source, at):
        at = frame_end
        bad += stream.feed(data)
        if held is not None:
            held.push_teacher(stream, valid - held.size("teacher"))
            if held.size("teacher") == valid:
                held.save(valid_dir)
                held = None
        new += store.push_teacher(stream, len(stream))
        done = have + new >= positions
        if new >= chunk or done:
            save()
        if time.time() - last > 10 or done:
            last = time.time()
            print(f"Ustoz: {have + new:,}/{positions:,} dars | yaroqsiz {bad:,}", flush=True)
        if done:
            break
    if new:
        save()
    return have

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=30_000_000)
    p.add_argument("--out", default="checkpoints/data")
    p.add_argument("--source", default=URL, help="havola yoki diskdagi fayl (Lichess formatida)")
    args = p.parse_args()
    if args.positions < 1:
        raise SystemExit("--positions musbat bo'lishi kerak")
    n = prepare(args.source, args.out, args.positions)
    print(f"Tayyor: {n:,} dars, {args.out}")

if __name__ == "__main__":
    main()
