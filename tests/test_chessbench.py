import chess
import torch
import train
import types
import pytest
import struct
import numpy as np
from network import ChessNet
import chess_engine_rs as rs

START = chess.STARTING_FEN
LEGAL = rs.GameState.from_fen(START).legal_actions()[0]

def bag(records):
    out, ends = b"", []
    for fen, uci, wp in records:
        out += bytes([len(fen)]) + fen.encode() + bytes([len(uci)]) + uci.encode()
        out += struct.pack(">d", wp)
        ends.append(len(out))
    return out + b"".join(struct.pack("<q", e) for e in ends)

@pytest.fixture
def bag_file(tmp_path):
    p = tmp_path / "av.bag"
    p.write_bytes(bag([(START, "e2e4", 0.6), (START, "g1f3", 0.55), (START, "e2e5", 0.5)]))
    return str(p)

def test_records_load_into_av_and_are_not_saved(bag_file, tmp_path):
    r = rs.Replay(1, teacher=10, av=10)
    assert r.push_chessbench(bag_file) == (2, 1)
    fen, _, policy, _, q, _, _, _ = r.get("av", 0)
    assert fen.split()[0] == START.split()[0] and len(policy) == 1
    assert q == pytest.approx(0.2, abs=1e-5)
    r.save(str(tmp_path / "data"))
    assert rs.count_records(str(tmp_path / "data")).get("av", 0) == 0

def test_av_rows_in_batch_carry_one_move_and_its_value(bag_file):
    r = rs.Replay(1, av=10)
    r.push_chessbench(bag_file)
    b = r.batch(3, av=8)
    assert (b["source"] == train.SOURCE_AV).all()
    assert np.allclose(b["pi"].sum(1), 1.0) and ((b["pi"] > 0).sum(1) == 1).all()
    assert all(min(abs(v - 0.2), abs(v - 0.1)) < 1e-5 for v in b["q"])

def test_batch_counts_reserve_av_share():
    args = types.SimpleNamespace(batch_size=1000, av_frac=0.4, tb_distill_frac=0.0)
    r = rs.Replay(1, teacher=10, av=10)
    r.push("teacher", [([START], [LEGAL], [1.0], 1, 0.0, 0, False, False)])
    r.push("av", [([START], [LEGAL], [1.0], 1, 0.0, 0, False, False)])
    c = train.batch_counts(args, r, teacher_share=1.0)
    assert c["av"] == 400 and c["teacher"] + c["selfplay"] == 600
    empty = rs.Replay(1, teacher=10, av=10)
    empty.push("teacher", [([START], [LEGAL], [1.0], 1, 0.0, 0, False, False)])
    assert train.batch_counts(args, empty, teacher_share=1.0)["av"] == 0

def test_av_head_is_optional_and_old_weights_load():
    old = ChessNet(d_model=32, n_layers=1, n_heads=4)
    new = ChessNet(d_model=32, n_layers=1, n_heads=4, av_head=True)
    new.load_state_dict(old.state_dict())
    x = torch.zeros(2, rs.input_size())
    assert len(old(x)) == 3 and len(new(x)) == 3 and len(new(x, with_av=True)) == 4
    with pytest.raises(ValueError):
        old(x, with_av=True)
    with pytest.raises(RuntimeError):
        old.load_state_dict(new.state_dict())
    assert ChessNet(**new.hparams).av_head is not None
