from __future__ import annotations

import os
import json
import time
import struct
import lessons
import argparse
import contextlib
import http.client
import urllib.error
import urllib.request
import chess_engine_rs as rs
from collections.abc import Iterator

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
VALID = 20_000
PART_FILES = 30
FILE_ROWS = 1_000_000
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

def part_name(seq: int) -> str:
    return f"part-{(seq - 1) // PART_FILES + 1:02d}-{seq:04d}.parquet"

def prepare(source: str, out: str, positions: int, valid: int = VALID, rows: int = FILE_ROWS) -> int:
    train_dir, valid_dir = os.path.join(out, "data", "train"), os.path.join(out, "data", "validation")
    state = os.path.join(out, STATE)
    at = have = seq = 0
    held = rs.Replay(1, teacher=valid)
    if os.path.exists(state):
        with open(state, encoding="utf-8") as f:
            saved = json.load(f)
        at, have, seq, held = saved["bayt"], saved["dars"], saved["fayllar"], None
    if have >= positions:
        return have
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)
    cap = 2 * rows + 1_000_000
    store = rs.Replay(1, teacher=cap)
    stream = rs.EvalStream()
    bad, last = 0, 0.0
    def hold() -> None:
        nonlocal held
        if held is not None and held.size("teacher"):
            lessons.write_lessons(held, os.path.join(valid_dir, "validation.parquet"))
        held = None
    def save() -> None:
        nonlocal have, seq
        hold()
        seq += 1
        lessons.write_lessons(store, os.path.join(train_dir, part_name(seq)))
        have += store.size("teacher")
        store.set_capacity("teacher", 0)
        store.set_capacity("teacher", cap)
        with open(state + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"bayt": at, "dars": have, "fayllar": seq}, f)
        os.replace(state + ".tmp", state)
    for frame_end, data in read_frames(source, at):
        at = frame_end
        bad += stream.feed(data)
        if held is not None:
            held.push_teacher(stream, valid - held.size("teacher"))
            if held.size("teacher") == valid:
                hold()
        store.push_teacher(stream, len(stream))
        done = have + store.size("teacher") >= positions
        if store.size("teacher") >= rows or (done and store.size("teacher")):
            save()
        if time.time() - last > 10 or done:
            last = time.time()
            print(f"Ustoz: {have + store.size('teacher'):,}/{positions:,} dars | yaroqsiz {bad:,}", flush=True)
        if done:
            break
    if store.size("teacher"):
        save()
    hold()
    return have

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=30_000_000)
    p.add_argument("--out", default="CHESS_DATASET", help="Hugging Face tuzilishidagi papka: data/train va data/validation")
    p.add_argument("--source", default=URL, help="havola yoki diskdagi fayl (Lichess formatida)")
    args = p.parse_args()
    if args.positions < 1:
        raise SystemExit("--positions musbat bo'lishi kerak")
    n = prepare(args.source, args.out, args.positions)
    print(f"Tayyor: {n:,} dars, {args.out}")

if __name__ == "__main__":
    main()
