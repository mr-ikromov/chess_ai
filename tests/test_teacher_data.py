from __future__ import annotations

import os
import gzip
import json
import math
import chess
import pytest
import teacher
import threading
import http.server
import chess_engine_rs as rs
from records import load_lessons, records

SAMPLE = os.path.join(os.path.dirname(__file__), "data", "lichess_sample.jsonl.zst")

@pytest.fixture(scope="module")
def rows() -> list[dict]:
    with gzip.open(SAMPLE.replace(".zst", ".gz")) as f:
        return [json.loads(line) for line in f]

def all_lessons(source=SAMPLE):
    stream = rs.EvalStream()
    with open(source, "rb") as f:
        skipped = stream.feed(f.read())
    replay = rs.Replay(1, teacher=1_000_000)
    replay.push_teacher(stream, 10**9)
    return records(replay, "teacher"), skipped

def chosen_eval(evals: list[dict]) -> dict:
    evals = [e for e in evals if e["pvs"]]
    deepest = max(e["depth"] for e in evals)
    need = min(deepest, max(20, math.ceil(deepest * 0.7)))
    return max((e for e in evals if e["depth"] >= need), key=lambda e: (len(e["pvs"]), e["depth"]))

def test_sample_has_lessons_where_the_deepest_eval_is_not_used(rows):
    differs = sum(
        chosen_eval(r["evals"]) is not max((e for e in r["evals"] if e["pvs"]), key=lambda e: e["depth"])
        for r in rows if any(e["pvs"] for e in r["evals"])
    )
    assert differs > 0

def test_lessons_match_the_file(rows):
    lessons, skipped = all_lessons()
    assert len(lessons) + skipped == len(rows) and len(lessons) > 0.98 * len(rows)
    by_fen = {" ".join(r.fen.split(" ")[:3]): r for r in lessons}
    checked = castled = 0
    for row in rows:
        b = chess.Board(row["fen"] + " 0 1", chess960=False)
        r = by_fen.get(" ".join(row["fen"].split(" ")[:3]))
        if b.status() != chess.STATUS_VALID or b.is_game_over():
            assert r is None, row["fen"]
            continue
        ev = chosen_eval(row["evals"])
        side = 1 if b.turn else -1
        def key(pv, side=side):
            if "mate" in pv:
                m = pv["mate"] * side
                return 10**6 - m if m > 0 else -(10**6) - m
            return pv["cp"] * side
        best = max(ev["pvs"], key=key)
        placed = {}
        for a, p in r.policy.items():
            g = rs.GameState.from_fen(r.fen)
            g.apply(a)
            placed[g.fen().split(" ")[0]] = p
        m = b.parse_uci(best["line"].split(" ")[0])
        castled += b.is_castling(m)
        b.push(m)
        top = placed.get(b.board_fen())
        assert top is not None, row["fen"]
        if "mate" in best:
            assert r.q == math.copysign(1, best["mate"] * side)
            assert r.plies_left == 2 * abs(best["mate"]) - (best["mate"] * side > 0)
        else:
            assert r.plies_left == 0 and abs(r.q) <= 1
            assert r.q * best["cp"] * side >= 0, "baho ishorasi teskari"
        assert top == max(placed.values()), f"eng yaxshi yurish ustun emas: {row['fen']}"
        assert abs(sum(placed.values()) - 1) < 1e-3
        checked += 1
    assert checked == len(lessons) and castled > 0

def stored(out: str, part: str) -> list[str]:
    replay = load_lessons(rs.Replay(1, teacher=100_000), os.path.join(out, "data", part))
    return [x.fen for x in records(replay, "teacher")]

def test_prepare_holds_out_validation(tmp_path):
    want = [r.fen for r in all_lessons()[0]]
    out = str(tmp_path / "d")
    n = teacher.prepare(SAMPLE, out, 10**9, valid=100, rows=300)
    assert n == len(want) - 100
    assert stored(out, "validation") == want[:100]
    assert stored(out, "train") == want[100:]

def test_prepare_resumes_without_rereading_the_start(tmp_path, monkeypatch):
    want = [r.fen for r in all_lessons()[0]]
    out, asked = str(tmp_path / "d"), []
    real = teacher._open
    monkeypatch.setattr(teacher, "_open", lambda s, at: asked.append(at) or real(s, at))
    first = teacher.prepare(SAMPLE, out, 700, valid=100, rows=300)
    assert 700 <= first < 1200
    assert teacher.prepare(SAMPLE, out, 700, valid=100, rows=300) == first and len(asked) == 1
    total = teacher.prepare(SAMPLE, out, 10**9, valid=100, rows=300)
    assert asked[1] > 0, "fayl boshidan qayta o'qildi"
    got = stored(out, "train")
    assert len(got) == total and len(set(got)) == len(set(want[100:]) & set(got))
    assert total >= len(want) - 101, "davom etganda bo'lak chegarasidagi bitta qatordan ko'p yo'qoldi"
    assert stored(out, "validation") == want[:100]

def test_download_survives_broken_connections(monkeypatch):
    with open(SAMPLE, "rb") as f:
        payload = f.read()
    monkeypatch.setattr(teacher.time, "sleep", lambda s: None)
    starts = []
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            at = int(self.headers["Range"].split("=")[1].rstrip("-"))
            starts.append(at)
            self.send_response(206)
            self.send_header("Content-Length", str(len(payload) - at))
            self.end_headers()
            self.wfile.write(payload[at:at + len(payload) // 3])
        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/x.zst"
    try:
        got = list(teacher.read_frames(url))
        assert list(teacher.read_frames(url, len(payload))) == []
    finally:
        srv.shutdown()
    assert got == list(teacher.read_frames(SAMPLE))
    assert got[-1][0] == len(payload) and len(starts) >= 4

def test_garbage_source_is_an_error(tmp_path):
    bad = tmp_path / "x.zst"
    for raw in (b"bu zstd emas" * 100, teacher.HEAD.pack(teacher.HEAD_MAGIC, 4, 999) + b"kesilgan"):
        bad.write_bytes(raw)
        with pytest.raises(SystemExit):
            teacher.prepare(str(bad), str(tmp_path / "d"), 10)
