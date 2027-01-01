from __future__ import annotations

import os
import json
import chess
import pytest
import lessons
import teacher
import pyarrow as pa
import pyarrow.parquet as pq
import chess_engine_rs as rs
from records import load_lessons, records

SAMPLE = os.path.join(os.path.dirname(__file__), "data", "lichess_sample.jsonl.zst")
FENS = [
    chess.STARTING_FEN,
    "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PpPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PpPBBPPP/R3K2R b KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/2P2k2/8/8/8/8/5Kp1/7R b - - 0 1",
]

@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> str:
    out = str(tmp_path_factory.mktemp("lessons"))
    teacher.prepare(SAMPLE, out, 10**9, valid=100, rows=300)
    return out

def train_files(folder: str) -> list[str]:
    return sorted(os.listdir(os.path.join(folder, "data", "train")))

def lichess_lessons() -> list:
    stream = rs.EvalStream()
    with open(SAMPLE, "rb") as f:
        stream.feed(f.read())
    replay = rs.Replay(1, teacher=1_000_000)
    replay.push_teacher(stream, 10**9)
    return records(replay, "teacher")

def same(a, b) -> bool:
    return ((a.fen, a.z, a.plies_left, a.history) == (b.fen, b.z, b.plies_left, b.history)
            and abs(a.q - b.q) < 1e-6 and a.policy.keys() == b.policy.keys()
            and all(abs(a.policy[k] - b.policy[k]) < 1e-6 for k in a.policy))

def streamed(folder: str, state: str, n: int, **kw) -> list:
    replay = rs.Replay(1, teacher=10**6)
    stream = lessons.LessonStream(folder, "*.parquet", state, **kw)
    stream.feed(replay, n)
    stream.save()
    stream.close()
    return records(replay, "teacher")

@pytest.mark.parametrize("fen", FENS)
def test_every_legal_move_survives_the_parquet_round_trip(fen, tmp_path):
    board = chess.Board(fen)
    actions = rs.GameState.from_fen(fen).legal_actions()
    probs = [1.0 / len(actions)] * len(actions)
    row = lessons.lesson_row((fen, [], list(zip(actions, probs)), 1, 0.25, 0))
    assert sorted(row[2]) == sorted(m.uci() for m in board.legal_moves)
    path = str(tmp_path / "a.parquet")
    pq.write_table(lessons.table([row]), path)
    with open(path, "rb") as f:
        (_, n, part), = lessons.blocks(f.read())
    replay = rs.Replay(1, teacher=1)
    replay.push_lessons(part, 1)
    (got,) = records(replay, "teacher")
    assert n == 1 and part.bad == 0 and sorted(got.policy) == sorted(actions)
    assert (got.z, got.q, got.plies_left) == (1, 0.25, 0)

def test_lessons_are_the_same_as_straight_from_lichess(folder):
    want = lichess_lessons()
    valid = records(lessons.validation(folder), "teacher")
    train = records(load_lessons(rs.Replay(1, teacher=10**6), os.path.join(folder, "data", "train")), "teacher")
    assert len(valid) == 100 and len(valid) + len(train) == len(want)
    assert all(same(a, b) for a, b in zip(want, valid + train))

def test_teacher_writes_the_hugging_face_layout(folder):
    names = train_files(folder)
    assert names[0] == "part-01-0001.parquet" and len(names) > 3
    assert os.listdir(os.path.join(folder, "data", "validation")) == ["validation.parquet"]
    assert pq.read_schema(os.path.join(folder, "data", "train", names[0])) == lessons.SCHEMA
    assert [teacher.part_name(i) for i in (1, 30, 31)] == [
        "part-01-0001.parquet", "part-01-0030.parquet", "part-02-0031.parquet"]

def test_stream_resumes_where_it_stopped(folder, tmp_path):
    whole = streamed(folder, str(tmp_path / "a.json"), 1200)
    state = str(tmp_path / "b.json")
    first = streamed(folder, state, 700)
    saved = json.load(open(state, encoding="utf-8"))
    assert saved["jami"] == 700 and saved["fayl"] in train_files(folder)
    second = streamed(folder, state, 500)
    assert len(whole) == 1200
    assert all(same(a, b) for a, b in zip(whole, first + second))

def test_a_lap_reads_every_lesson_once_and_the_next_lap_is_reshuffled(folder, tmp_path, capsys):
    train = load_lessons(rs.Replay(1, teacher=10**6), os.path.join(folder, "data", "train"))
    total = train.size("teacher")
    got = streamed(folder, str(tmp_path / "s.json"), total + 300)
    assert sorted(r.fen for r in got[:total]) == sorted(r.fen for r in records(train, "teacher"))
    assert "2-aylana boshlandi" in capsys.readouterr().out
    stream = lessons.LessonStream(folder, "*.parquet", str(tmp_path / "x.json"))
    assert sorted(stream.order(0)) == sorted(stream.order(1)) and stream.order(0) != stream.order(1)
    stream.close()

def test_reuse_pattern_and_ranks_pick_what_is_read(folder, tmp_path):
    state = str(tmp_path / "r.json")
    assert len(streamed(folder, state, 100, reuse=4.0)) == 25
    names = train_files(folder)
    ranks = [lessons.LessonStream(folder, "*.parquet", state, rank=r, world=2) for r in (0, 1)]
    paths = [{os.path.basename(p) for p in s.paths} for s in ranks]
    assert not paths[0] & paths[1] and paths[0] | paths[1] == set(names)
    one = lessons.LessonStream(folder, "part-01-0002.parquet", state)
    assert [os.path.basename(p) for p in one.paths] == ["part-01-0002.parquet"]
    for s in (*ranks, one):
        s.close()

def test_fill_tops_up_the_mixing_buffer(folder, tmp_path):
    replay = rs.Replay(1, teacher=450)
    stream = lessons.LessonStream(folder, "*.parquet", str(tmp_path / "f.json"))
    stream.fill(replay)
    stream.close()
    assert replay.size("teacher") == 450 and stream.pos["jami"] == 450

def test_bad_sources_stop_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="darslik papkasi ham"):
        lessons.open_source(str(tmp_path / "yoq"))
    with pytest.raises(SystemExit, match="darslik fayli qolmadi"):
        lessons.LessonStream(str(tmp_path), "*.parquet", str(tmp_path / "s.json"))
    with pytest.raises(SystemExit, match="validation"):
        lessons.validation(str(tmp_path))
    train = tmp_path / "data" / "train"
    train.mkdir(parents=True)
    row = lessons.lesson_row((chess.STARTING_FEN, [], [(0, 1.0)], 1, 0.0, 0))
    broken = row[:2] + (["e2e5"],) + row[3:]
    pq.write_table(lessons.table([broken] * 5), str(train / "part-01-0001.parquet"))
    stream = lessons.LessonStream(str(tmp_path), "*.parquet", str(tmp_path / "s.json"))
    with pytest.raises(SystemExit, match="yaroqli dars yo'q"):
        stream.feed(rs.Replay(1, teacher=10), 5)
    (train / "part-01-0001.parquet").write_bytes(b"parquet emas")
    stream = lessons.LessonStream(str(tmp_path), "*.parquet", str(tmp_path / "t.json"))
    with pytest.raises(SystemExit, match="Darsliklar o'qilmadi"):
        stream.feed(rs.Replay(1, teacher=10), 5)

def test_plain_string_wdl_column_is_accepted(tmp_path):
    row = lessons.lesson_row((chess.STARTING_FEN, [], [(rs.GameState.from_fen(chess.STARTING_FEN).legal_actions()[0], 1.0)], 2, -0.5, 9))
    plain = lessons.table([row]).cast(lessons.SCHEMA.set(5, pa.field("wdl", pa.string())))
    path = str(tmp_path / "p.parquet")
    pq.write_table(plain, path)
    with open(path, "rb") as f:
        (_, _, part), = lessons.blocks(f.read())
    replay = rs.Replay(1, teacher=1)
    replay.push_lessons(part, 1)
    (got,) = records(replay, "teacher")
    assert (got.z, got.q, got.plies_left) == (2, -0.5, 9)
