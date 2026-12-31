import os
import sys
import glob
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pyarrow as pa
import pyarrow.parquet as pq
import chess_engine_rs as rs

FILE_ROWS = 1_000_000
FILES = "abcdefgh"
WDL = ("win", "draw", "loss")
PROMO = {1: "n", 2: "b", 3: "r"}
UNDER = {"n": 1, "b": 2, "r": 3, "q": 0}
ACTIONS = rs.action_squares()
CODES = {sq: a for a, sq in enumerate(ACTIONS) if sq is not None}
SCHEMA = pa.schema([
    ("fen", pa.string()),
    ("best_move", pa.string()),
    ("moves", pa.list_(pa.string())),
    ("probs", pa.list_(pa.float32())),
    ("value", pa.float32()),
    ("wdl", pa.dictionary(pa.int8(), pa.string())),
    ("mate_plies", pa.uint16()),
])

def square(name: str) -> int:
    return FILES.index(name[0]) + 8 * (int(name[1]) - 1)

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

def uci_action(move: str, black: bool) -> int:
    frm, to = square(move[:2]), square(move[2:4])
    if black:
        frm, to = frm ^ 56, to ^ 56
    return CODES[(frm, to, UNDER[move[4:] or "q"])]

def lesson_row(record: tuple) -> tuple:
    fen, _, policy, z, q, plies_left = record[:6]
    moves = [action_uci(a, fen) for a, _ in policy]
    probs = [p for _, p in policy]
    best = moves[max(range(len(probs)), key=probs.__getitem__)]
    return fen, best, moves, probs, q, WDL[z], plies_left or None

def lesson_record(fen: str, moves: list[str], probs: list[float], value: float, wdl: str, mate: int | None) -> tuple:
    black = fen.split()[1] == "b"
    actions = [uci_action(m, black) for m in moves]
    return [fen], actions, probs, WDL.index(wdl), value, mate or 0, False, False

def table(rows: list[tuple]) -> pa.Table:
    cols = list(zip(*rows))
    wdl = pa.array(cols[5], pa.string()).dictionary_encode().cast(SCHEMA.field("wdl").type)
    arrays = [pa.array(c, f.type) for c, f in zip(cols[:5], SCHEMA)] + [wdl, pa.array(cols[6], pa.uint16())]
    return pa.table(arrays, schema=SCHEMA)

def load_part(path: str) -> rs.Replay:
    n = rs.count_records(path)["teacher"]
    if n == 0:
        raise SystemExit(f"{path}: ustoz darslari topilmadi")
    replay = rs.Replay(1, teacher=n)
    replay.load(path, 0, 1)
    return replay

def write_parquet(replay: rs.Replay, path: str, start: int, stop: int) -> None:
    rows = [lesson_row(replay.get("teacher", i)) for i in range(start, stop)]
    pq.write_table(table(rows), path + ".tmp", compression="zstd", compression_level=6, row_group_size=100_000)
    os.replace(path + ".tmp", path)

def lesson_parts(src: str) -> list[str]:
    return sorted(d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d, "valid")))

def export(src: str, dst: str) -> None:
    parts = lesson_parts(src)
    if not parts:
        raise SystemExit(f"{src}: ichida valid/ bor darslik qismlari yo'q")
    train, valid = os.path.join(dst, "data", "train"), os.path.join(dst, "data", "validation")
    os.makedirs(train, exist_ok=True)
    os.makedirs(valid, exist_ok=True)
    out = os.path.join(valid, "validation.parquet")
    if not os.path.exists(out):
        replay = load_part(os.path.join(src, parts[0], "valid"))
        write_parquet(replay, out, 0, replay.size("teacher"))
    seq = 0
    for k, part in enumerate(parts, 1):
        replay = None
        n = rs.count_records(os.path.join(src, part))["teacher"]
        for start in range(0, n, FILE_ROWS):
            seq += 1
            out = os.path.join(train, f"part-{k:02d}-{seq:04d}.parquet")
            if os.path.exists(out):
                continue
            replay = replay or load_part(os.path.join(src, part))
            write_parquet(replay, out, start, min(start + FILE_ROWS, n))
        print(f"{part} -> part-{k:02d}: {n:,} dars", flush=True)

def parquet_records(path: str):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=100_000):
        cols = [batch.column(c).to_pylist() for c in ("fen", "moves", "probs", "value", "wdl", "mate_plies")]
        yield [lesson_record(*row) for row in zip(*cols)]

def save_records(records: list[tuple], out: str) -> None:
    replay = rs.Replay(1, teacher=len(records))
    replay.push("teacher", records)
    replay.save(out)

def import_(src: str, dst: str) -> None:
    files = sorted(glob.glob(os.path.join(src, "data", "train", "part-*.parquet")))
    valid = sorted(glob.glob(os.path.join(src, "data", "validation", "*.parquet")))
    if not files or not valid:
        raise SystemExit(f"{src}: data/train/part-*.parquet yoki data/validation/ topilmadi")
    held = [r for f in valid for batch in parquet_records(f) for r in batch]
    parts: dict[str, list[str]] = {}
    for f in files:
        parts.setdefault("-".join(os.path.basename(f).split("-")[:2]), []).append(f)
    for part, chunk_files in parts.items():
        out = os.path.join(dst, part)
        manifest = os.path.join(out, "soni.json")
        if os.path.exists(manifest):
            print(f"{part}: tayyor, o'tkazib yuborildi", flush=True)
            continue
        if os.path.isdir(out) and os.listdir(out):
            raise SystemExit(f"{out}: oldingi chala import bor, papkani o'chirib qayta ishga tushiring")
        save_records(held, os.path.join(out, "valid"))
        store = rs.Replay(1, teacher=max(pq.ParquetFile(f).metadata.num_rows for f in chunk_files))
        n = 0
        for f in chunk_files:
            for batch in parquet_records(f):
                store.push("teacher", batch)
                n += len(batch)
            store.save(out)
        with open(manifest + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"dars": n, "fayllar": len(chunk_files)}, fh)
        os.replace(manifest + ".tmp", manifest)
        print(f"{part}: {n:,} dars, {len(chunk_files)} bo'lak", flush=True)

def main() -> None:
    p = argparse.ArgumentParser(description="Darsliklar va Hugging Face (Parquet) formati orasida o'girish")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="Darslik qismlari (.chunk) -> Hugging Face papkasi (Parquet)")
    e.add_argument("src", help="Ichida valid/ bor qismlar papkasi, masalan CHESS_DATASET")
    e.add_argument("dst", help="Hugging Face'ga yuklanadigan papka")
    i = sub.add_parser("import", help="Hugging Face papkasi (Parquet) -> train.py uchun darslik qismlari")
    i.add_argument("src", help="hf download bilan yuklangan papka (ichida data/)")
    i.add_argument("dst", help="Qismlar yoziladigan papka, keyin train.py --dataset shu papka")
    args = p.parse_args()
    (export if args.cmd == "export" else import_)(args.src, args.dst)

if __name__ == "__main__":
    main()
