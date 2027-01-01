from __future__ import annotations

import os
import json
import time
import queue
import random
import fsspec
import threading
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import chess_engine_rs as rs
from huggingface_hub import HfFileSystem

BLOCK = 100_000
AHEAD = 8
RETRIES = 8
FILES = "abcdefgh"
WDL = ("win", "draw", "loss")
PROMO = {1: "n", 2: "b", 3: "r"}
ACTIONS = rs.action_squares()
SCHEMA = pa.schema([
    ("fen", pa.string()),
    ("best_move", pa.string()),
    ("moves", pa.list_(pa.string())),
    ("probs", pa.list_(pa.float32())),
    ("value", pa.float32()),
    ("wdl", pa.dictionary(pa.int8(), pa.string())),
    ("mate_plies", pa.uint16()),
])

def square_name(sq: int) -> str:
    return FILES[sq % 8] + str(sq // 8 + 1)

def piece_at(fen: str, sq: int) -> str:
    row = fen.split("/")[7 - sq // 8]
    row = "".join("." * int(c) if c.isdigit() else c for c in row)
    return row[sq % 8]

def action_uci(action: int, fen: str) -> str:
    frm, to, under = ACTIONS[action]
    if fen.split()[1] == "b":
        frm, to = frm ^ 56, to ^ 56
    move = square_name(frm) + square_name(to)
    if under:
        return move + PROMO[under]
    if action % 73 < 56 and to // 8 in (0, 7) and piece_at(fen, frm) in "Pp":
        return move + "q"
    return move

def lesson_row(record: tuple) -> tuple:
    fen, _, policy, z, q, plies_left = record[:6]
    moves = [action_uci(a, fen) for a, _ in policy]
    probs = [p for _, p in policy]
    best = moves[max(range(len(probs)), key=probs.__getitem__)]
    return fen, best, moves, probs, q, WDL[z], plies_left or None

def table(rows: list[tuple]) -> pa.Table:
    cols = list(zip(*rows))
    wdl = pa.array(cols[5], pa.string()).dictionary_encode().cast(SCHEMA.field("wdl").type)
    arrays = [pa.array(c, f.type) for c, f in zip(cols[:5], SCHEMA)] + [wdl, pa.array(cols[6], pa.uint16())]
    return pa.table(arrays, schema=SCHEMA)

def write_lessons(replay: rs.Replay, path: str) -> None:
    rows = [lesson_row(replay.get("teacher", i)) for i in range(replay.size("teacher"))]
    pq.write_table(table(rows), path + ".tmp", compression="zstd", compression_level=6, row_group_size=BLOCK)
    os.replace(path + ".tmp", path)

def open_source(source: str) -> tuple[fsspec.AbstractFileSystem, str]:
    if os.path.isdir(source):
        return fsspec.filesystem("file"), os.path.abspath(source)
    if source.count("/") != 1 or os.path.exists(source):
        raise SystemExit(f"--lessons {source}: darslik papkasi ham, Hugging Face dataseti (egasi/nomi) ham emas")
    return HfFileSystem(), f"datasets/{source}"

def fetch(fs: fsspec.AbstractFileSystem, path: str) -> bytes:
    for attempt in range(RETRIES + 1):
        try:
            return fs.cat_file(path)
        except FileNotFoundError:
            raise
        except Exception as e:
            if attempt == RETRIES:
                raise SystemExit(f"{path} o'qilmadi: {e}") from e
            time.sleep(min(2.0**attempt, 60.0))

def offsets(arr: pa.Array) -> np.ndarray:
    return np.frombuffer(arr.buffers()[1], np.int32)[arr.offset:arr.offset + len(arr) + 1]

def text_bytes(arr: pa.Array) -> np.ndarray:
    buf = arr.buffers()[2]
    return np.zeros(0, np.uint8) if buf is None else np.frombuffer(buf, np.uint8)

def to_lessons(batch: pa.RecordBatch) -> rs.Lessons:
    fen, moves, probs, wdl = (batch.column(c) for c in ("fen", "moves", "probs", "wdl"))
    if not pa.types.is_dictionary(wdl.type):
        wdl = wdl.dictionary_encode()
    codes = np.array([WDL.index(s) for s in wdl.dictionary.to_pylist()], np.uint8)
    return rs.Lessons(
        offsets(fen), text_bytes(fen),
        offsets(moves), offsets(moves.values), text_bytes(moves.values),
        offsets(probs), probs.values.to_numpy(),
        batch.column("value").to_numpy(), codes[wdl.indices.to_numpy()],
        batch.column("mate_plies").fill_null(0).to_numpy(),
    )

def blocks(data: bytes, skip: int = 0):
    start = 0
    for batch in pq.ParquetFile(pa.BufferReader(data)).iter_batches(BLOCK):
        end = start + batch.num_rows
        if end > skip:
            cut = max(skip - start, 0)
            yield start + cut, batch.num_rows - cut, to_lessons(batch.slice(cut))
        start = end

def validation(source: str) -> rs.Replay:
    fs, root = open_source(source)
    paths = sorted(fs.glob(f"{root}/data/validation/*.parquet"))
    if not paths:
        raise SystemExit(f"{source}: data/validation/*.parquet topilmadi")
    parts = [lessons for path in paths for _, _, lessons in blocks(fetch(fs, path))]
    replay = rs.Replay(1, teacher=sum(map(len, parts)))
    for lessons in parts:
        replay.push_lessons(lessons, len(lessons))
    return replay

class LessonStream:
    def __init__(self, source: str, pattern: str, state: str, seed: int = 0, reuse: float = 1.0, rank: int = 0, world: int = 1) -> None:
        self.fs, root = open_source(source)
        self.paths = sorted(self.fs.glob(f"{root}/data/train/{pattern}"))[rank::world]
        if not self.paths:
            raise SystemExit(f"{source}: data/train/{pattern} bo'yicha {rank}-jarayonga darslik fayli qolmadi")
        self.state, self.seed, self.reuse = state, seed, reuse
        self.pos = {"aylana": 0, "fayl": None, "qator": 0, "jami": 0}
        if os.path.exists(state):
            with open(state, encoding="utf-8") as f:
                self.pos.update(json.load(f))
        self.owed, self.lessons, self.item = 0.0, None, None
        self.queue: queue.Queue = queue.Queue(AHEAD)
        self.stop = threading.Event()
        threading.Thread(target=self.read, daemon=True).start()

    def order(self, lap: int) -> list[str]:
        paths = list(self.paths)
        random.Random(f"{self.seed}-{lap}").shuffle(paths)
        return paths

    def start(self) -> tuple[int, int, int]:
        lap, name = self.pos["aylana"], self.pos["fayl"]
        names = [os.path.basename(p) for p in self.order(lap)]
        if name in names:
            return lap, names.index(name), self.pos["qator"]
        if name is not None:
            print(f"OGOHLANTIRISH: {name} tanlangan darsliklar orasida yo'q, {lap + 1}-aylana boshidan o'qiladi")
        return lap, 0, 0

    def put(self, item) -> bool:
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=1.0)
                return True
            except queue.Full:
                continue
        return False

    def read(self) -> None:
        try:
            lap, first, row = self.start()
            while True:
                for path in self.order(lap)[first:]:
                    name, good = os.path.basename(path), 0
                    for start, rows, lessons in blocks(fetch(self.fs, path), row):
                        good += len(lessons)
                        if lessons.bad:
                            print(f"OGOHLANTIRISH: {name}: {lessons.bad:,} ta yaroqsiz dars o'tkazib yuborildi")
                        if not self.put((lap, name, start, rows, lessons)):
                            return
                    if not good and not row:
                        raise SystemExit(f"{name}: yaroqli dars yo'q")
                    row = 0
                lap, first = lap + 1, 0
        except (Exception, SystemExit) as e:
            self.put(e)

    def take(self, replay: rs.Replay, n: int) -> int:
        if self.lessons is None or not len(self.lessons):
            item = self.queue.get()
            if isinstance(item, BaseException):
                raise SystemExit(f"Darsliklar o'qilmadi: {item}") from item
            if item[0] != self.pos["aylana"]:
                print(f"Darsliklar tugadi: {item[0] + 1}-aylana boshlandi")
            self.item, self.lessons, self.taken = item, item[4], 0
        got = replay.push_lessons(self.lessons, n)
        lap, name, start, rows, _ = self.item
        self.taken += got
        row = start + (rows if not len(self.lessons) else self.taken)
        self.pos.update(aylana=lap, fayl=name, qator=row, jami=self.pos["jami"] + got)
        return got

    def fill(self, replay: rs.Replay) -> None:
        want = replay.capacity("teacher")
        while replay.size("teacher") < want:
            self.take(replay, want - replay.size("teacher"))

    def feed(self, replay: rs.Replay, lessons: int) -> None:
        self.owed += lessons / self.reuse
        while self.owed >= 1.0:
            self.owed -= self.take(replay, int(self.owed))

    def where(self) -> str:
        return f"{self.pos['fayl']}, {self.pos['jami']:,} dars o'qildi, {self.pos['aylana'] + 1}-aylana"

    def save(self) -> None:
        with open(self.state + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.pos, f)
        os.replace(self.state + ".tmp", self.state)

    def close(self) -> None:
        self.stop.set()
