import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import argparse
from config import resolve_precision
from inference import TorchEvaluator, build_network_from_ckpt
from evaluate import InstantPlayer, SearchPlayer, load_openings, play_match

def evaluator(path: str, device: str, precision: str) -> TorchEvaluator:
    net = build_network_from_ckpt(path)
    net = net[0] if isinstance(net, tuple) else net
    use_amp, dtype = resolve_precision(precision, device)
    return TorchEvaluator(net.to(device), device, use_amp=use_amp, amp_dtype=dtype)

def main() -> None:
    p = argparse.ArgumentParser(description="Ikki modelning o'zaro o'yini")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("games", type=int)
    p.add_argument("sims", type=int, nargs="?", default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    args = p.parse_args()
    def player(path: str):
        ev = evaluator(path, args.device, args.precision)
        return SearchPlayer(ev, args.sims) if args.sims else InstantPlayer(ev, os.path.basename(path))
    res = play_match(player(args.a), player(args.b), args.games, load_openings())
    print("DUEL", res.line(), flush=True)

if __name__ == "__main__":
    main()
