import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from inference import TorchEvaluator, build_network_from_ckpt
from evaluate import InstantPlayer, SearchPlayer, load_openings, play_match

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def evaluator(path: str) -> TorchEvaluator:
    net = build_network_from_ckpt(path)
    net = net[0] if isinstance(net, tuple) else net
    return TorchEvaluator(net.to(DEVICE), DEVICE, use_amp=DEVICE == "cuda", amp_dtype=torch.float16)

def main() -> None:
    a, b, games = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sims = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    def player(path: str):
        name = os.path.basename(path)
        return SearchPlayer(evaluator(path), sims) if sims else InstantPlayer(evaluator(path), name)
    res = play_match(player(a), player(b), games, load_openings())
    print("DUEL", res.line(), flush=True)

if __name__ == "__main__":
    main()
