import os
import glob
import json
import chess
import shutil
import pytest
import teacher
from records import records
from tools import hf_dataset
import pyarrow.parquet as pq
import chess_engine_rs as rs
from train import lessons_ready

SAMPLE = os.path.join(os.path.dirname(__file__), "data", "lichess_sample.jsonl.zst")
FENS = [
    chess.STARTING_FEN,
    "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PpPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PpPBBPPP/R3K2R b KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/2P2k2/8/8/8/8/5Kp1/7R b - - 0 1",
]

@pytest.fixture(scope="module")
def source(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("src")
    teacher.prepare(SAMPLE, str(root / "a"), positions=10**9, valid=200, chunk=1000)
    shutil.copytree(root / "a", root / "b")
    return str(root)

def lessons(path: str) -> list:
    replay = rs.Replay(1, teacher=rs.count_records(path)["teacher"])
    replay.load(path, 0, 1)
    return records(replay, "teacher")

def same(a, b) -> None:
    assert (a.fen, a.z, a.q, a.plies_left) == (b.fen, b.z, b.q, b.plies_left)
    assert a.policy.keys() == b.policy.keys()
    assert all(abs(a.policy[k] - b.policy[k]) < 1e-4 for k in a.policy)

@pytest.mark.parametrize("fen", FENS)
def test_every_legal_move_survives_uci_round_trip(fen):
    board = chess.Board(fen)
    actions = rs.GameState.from_fen(fen).legal_actions()
    ucis = [hf_dataset.action_uci(a, fen) for a in actions]
    assert sorted(ucis) == sorted(m.uci() for m in board.legal_moves)
    assert [hf_dataset.uci_action(u, board.turn == chess.BLACK) for u in ucis] == actions

def test_export_writes_legal_parquet_rows(source, tmp_path, monkeypatch):
    monkeypatch.setattr(hf_dataset, "FILE_ROWS", 1000)
    hf_dataset.export(source, str(tmp_path))
    train = sorted(os.path.basename(f) for f in glob.glob(str(tmp_path / "data" / "train" / "*.parquet")))
    n = rs.count_records(os.path.join(source, "a"))["teacher"]
    per_part = -(-n // 1000)
    assert train == [f"part-{k:02d}-{i:04d}.parquet" for k in (1, 2) for i in range((k - 1) * per_part + 1, k * per_part + 1)]
    rows = pq.read_table(str(tmp_path / "data" / "train")).to_pylist()
    assert len(rows) == 2 * n
    assert pq.read_table(str(tmp_path / "data" / "validation")).num_rows == 200
    for r in rows[:500]:
        board = chess.Board(r["fen"])
        assert set(r["moves"]) <= {m.uci() for m in board.legal_moves}
        assert r["best_move"] == r["moves"][max(range(len(r["probs"])), key=r["probs"].__getitem__)]
        assert abs(sum(r["probs"]) - 1) < 1e-4 and -1 <= r["value"] <= 1 and r["wdl"] in ("win", "draw", "loss")

def test_import_restores_every_lesson_for_training(source, tmp_path, monkeypatch):
    monkeypatch.setattr(hf_dataset, "FILE_ROWS", 1000)
    hf = str(tmp_path / "hf")
    out = str(tmp_path / "out")
    hf_dataset.export(source, hf)
    hf_dataset.import_(hf, out)
    assert sorted(os.listdir(out)) == ["part-01", "part-02"]
    for part, name in (("part-01", "a"), ("part-02", "b")):
        got, want = lessons(os.path.join(out, part)), lessons(os.path.join(source, name))
        assert len(got) == len(want)
        for a, b in zip(got, want):
            same(a, b)
        for a, b in zip(lessons(os.path.join(out, part, "valid")), lessons(os.path.join(source, name, "valid"))):
            same(a, b)
        with open(os.path.join(out, part, "soni.json"), encoding="utf-8") as f:
            assert json.load(f) == {"dars": len(want), "fayllar": -(-len(want) // 1000)}
        assert lessons_ready(os.path.join(out, part), need_count=True)

def test_import_skips_finished_parts_and_refuses_half_done(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hf_dataset, "FILE_ROWS", 1000)
    hf = str(tmp_path / "hf")
    out = tmp_path / "out"
    hf_dataset.export(source, hf)
    hf_dataset.import_(hf, str(out))
    shutil.rmtree(out / "part-02")
    (out / "part-02").mkdir()
    (out / "part-02" / "0000000001-r0-teacher.chunk").write_bytes(b"x")
    with pytest.raises(SystemExit, match="chala import"):
        hf_dataset.import_(hf, str(out))
    assert "part-01: tayyor" in capsys.readouterr().out
