import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from checkpoint import load_ckpt

def main() -> None:
    ck = load_ckpt(sys.argv[1])
    if not ck.get("ema"):
        raise SystemExit(f"{sys.argv[1]} da EMA og'irliklari yo'q")
    assert set(ck["ema"]) == set(ck["model"]), "EMA kalitlari mos emas"
    torch.save({"model": ck["ema"], "hparams": ck["hparams"], "meta": ck["meta"]}, sys.argv[2])
    print("EMA", sys.argv[2], ck["meta"].get("iter"), ck["meta"].get("global_step"))

if __name__ == "__main__":
    main()
