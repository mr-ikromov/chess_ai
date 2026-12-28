import os
import sys
import torch
import random
import struct
import argparse
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chess_engine_rs as rs
from inference import build_network_from_ckpt

def varint(b, i):
    s = v = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return v, i

def read_positions(path):
    data = subprocess.run(["zstd", "-dcf", path], capture_output=True, check=True).stdout
    (start,) = struct.unpack("<Q", data[-8:])
    ends = np.frombuffer(data[start:], dtype="<i8")
    pos, prev = {}, 0
    for end in ends:
        rec = data[prev:end]
        prev = end
        n, i = varint(rec, 0)
        fen = rec[i:i + n].decode()
        i += n
        n, i = varint(rec, i)
        mv = rec[i:i + n].decode()
        i += n
        pos.setdefault(fen, []).append((mv, struct.unpack(">d", rec[i:i + 8])[0]))
    return pos

def action_table():
    return {sq: a for a, sq in enumerate(rs.action_squares()) if sq is not None}

UNDER = {"": 0, "q": 0, "n": 1, "b": 2, "r": 3}

def uci_action(table, fen, uci):
    f = (ord(uci[0]) - 97) + 8 * (int(uci[1]) - 1)
    t = (ord(uci[2]) - 97) + 8 * (int(uci[3]) - 1)
    if fen.split()[1] == "b":
        f, t = f ^ 56, t ^ 56
    return table.get((f, t, UNDER[uci[4:5]]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="ChessBench sinov fayli (.bag yoki .bag.zst)")
    ap.add_argument("--positions", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    torch.set_num_threads(8)
    pos = read_positions(a.test)
    fens = sorted(f for f, m in pos.items() if len(m) >= 2)
    random.Random(a.seed).shuffle(fens)
    fens = fens[: a.positions]
    table = action_table()
    xs, acts, wps, legal = [], [], [], []
    for fen in fens:
        g = rs.GameState.from_fen(fen)
        moves = [(uci_action(table, fen, m), w) for m, w in pos[fen]]
        assert all(m is not None for m, _ in moves), fen
        xs.append(np.asarray(g.encode(), dtype=np.float32))
        acts.append(np.array([m for m, _ in moves]))
        wps.append(np.array([w for _, w in moves]))
        legal.append(g.legal_actions())
    x = torch.from_numpy(np.stack(xs))
    print(f"{len(fens)} pozitsiya, o'rtacha {np.mean([len(v) for v in acts]):.1f} yurish", flush=True)
    for spec in a.models:
        name, path = spec.split("=", 1)
        net = build_network_from_ckpt(path)
        net = net[0] if isinstance(net, tuple) else net
        net.eval()
        has_av = getattr(net, "av_head", None) is not None
        pol, av = [], []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                out = net(x[i:i + 512], with_av=True) if has_av else net(x[i:i + 512])
                pol.append(out[0].numpy())
                if has_av:
                    av.append(out[3].numpy())
        heads = {"policy": np.concatenate(pol)}
        if has_av:
            heads["av"] = np.concatenate(av)
        parts = []
        for head, logits in heads.items():
            top = loss = 0.0
            for k in range(len(fens)):
                s = logits[k][acts[k]]
                pick = int(np.argmax(s))
                best = int(np.argmax(wps[k]))
                top += wps[k][pick] == wps[k][best]
                loss += wps[k][best] - wps[k][pick]
            parts.append(f"{head}: eng yaxshi {top / len(fens):.1%}, yo'qotish {loss / len(fens):.4f}")
        print(f"{name}: " + " | ".join(parts), flush=True)

if __name__ == "__main__":
    main()
