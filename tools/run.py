import os
import re
import sys
import glob
import time
import base64
import shutil
import signal
import hashlib
import argparse
import threading
import subprocess
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_FILES = ("latest.pt", "latest.pt.sha256", "best.pt", "best.pt.sha256")
PREV_FILES = ("latest.prev.pt", "latest.prev.pt.sha256")
SHOW = re.compile(r"\[USTOZ\]|Darslik|ChessBench|METRICS|Resume|Avtomatik|Boshlang|Pozitsiyalar|"
                  r"OGOHLANTIRISH|Error|error|Tugadi|budjeti|Sessiya")
AV_URL = "https://storage.googleapis.com/searchless_chess/data/train/action_value-{}-of-02148_data.bag"

def say(msg: str) -> None:
    print(f"[run {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def ok(cmd: list[str]) -> bool:
    return subprocess.run(cmd, capture_output=True).returncode == 0

def sh(cmd, **kw) -> None:
    subprocess.run(cmd, check=True, **kw)

def setup(rebuild: bool) -> None:
    if not ok([sys.executable, "-c", "import torch, numpy, psutil, chess"]):
        say("kutubxonalar o'rnatilmoqda")
        sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", os.path.join(ROOT, "requirements.txt")])
    if not rebuild and ok([sys.executable, "-c", "import chess_engine_rs"]):
        return
    cargo = shutil.which("cargo") or os.path.expanduser("~/.cargo/bin/cargo")
    if not os.path.exists(cargo):
        if os.name == "nt":
            raise SystemExit("Rust topilmadi: https://rustup.rs dan o'rnating va qayta ishga tushiring")
        say("Rust o'rnatilmoqda")
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q", shell=True)
        cargo = os.path.expanduser("~/.cargo/bin/cargo")
    if not ok([sys.executable, "-m", "maturin", "--version"]):
        sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "maturin"])
    env = dict(os.environ, PYO3_USE_ABI3_FORWARD_COMPATIBILITY="1",
               PATH=os.path.dirname(cargo) + os.pathsep + os.environ.get("PATH", ""))
    wheels = os.path.join(ROOT, "rust_engine", "target", "wheels")
    shutil.rmtree(wheels, ignore_errors=True)
    say("Rust dvigateli qurilmoqda")
    sh([sys.executable, "-m", "maturin", "build", "--release", "-i", sys.executable, "-o", wheels,
        "-m", os.path.join(ROOT, "rust_engine", "Cargo.toml")], env=env, stdout=subprocess.DEVNULL)
    sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--force-reinstall", "--no-deps",
        *glob.glob(os.path.join(wheels, "*.whl"))])

def tablebase(path: str) -> str:
    if os.path.exists(path):
        return path
    if os.path.exists(path + ".zst"):
        if not shutil.which("zstd"):
            raise SystemExit(f"{path}.zst ni ochish uchun zstd kerak (apt-get install zstd)")
        say(f"{path}.zst ochilmoqda")
        sh(["zstd", "-dqf", path + ".zst", "-o", path])
        return path
    say(f"{path} topilmadi: 4 donali tablebase yaratilmoqda (~12 daqiqa)")
    sh([sys.executable, "-c", f"import chess_engine_rs as rs; rs.Tablebase.generate_4piece().save({path!r})"])
    return path

def md5_b64(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return base64.b64encode(h.digest()).decode()

def av_shards(ids: list[str], cache: str) -> list[str]:
    os.makedirs(cache, exist_ok=True)
    out = []
    for i in ids:
        url = AV_URL.format(i)
        path = os.path.join(cache, os.path.basename(url))
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            parts = [h.strip().split("=", 1) for h in r.headers.get("x-goog-hash", "").split(",") if "=" in h]
        want = dict(parts).get("md5")
        if not (want and os.path.exists(path) and md5_b64(path) == want):
            say(f"ChessBench {i} yuklanmoqda")
            urllib.request.urlretrieve(url, path + ".tmp")
            os.replace(path + ".tmp", path)
        out.append(path)
    return out

def digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def keep_data(name: str) -> bool:
    return "teacher" not in name and name != "valid" and not name.endswith(".tmp")

def restore(work: str, backup: str, name: str) -> bool:
    if not backup or not os.path.exists(os.path.join(backup, "latest.pt")):
        return False
    if os.path.exists(os.path.join(work, "latest.pt")):
        return False
    os.makedirs(os.path.join(work, "data"), exist_ok=True)
    for f in CKPT_FILES + PREV_FILES:
        if os.path.exists(os.path.join(backup, f)):
            shutil.copy2(os.path.join(backup, f), os.path.join(work, f))
    src = os.path.join(backup, "data")
    for f in os.listdir(src) if os.path.isdir(src) else []:
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(work, "data", f))
    if os.path.exists(os.path.join(backup, f"{name}.log")):
        shutil.copy2(os.path.join(backup, f"{name}.log"), os.path.join(work, f"{name}.log"))
    return True

def sync(work: str, backup: str, name: str) -> bool:
    latest = os.path.join(work, "latest.pt")
    if not backup or not os.path.exists(latest) or not os.path.exists(latest + ".sha256"):
        return False
    snap = os.path.join(work, "sync.pt")
    shutil.copy2(latest, snap)
    with open(latest + ".sha256", encoding="utf-8") as f:
        want = f.read().strip()
    if digest(snap) != want:
        say("zaxira o'tkazildi: latest.pt yozilayotgan edi")
        return False
    os.makedirs(os.path.join(backup, "data"), exist_ok=True)
    old = os.path.join(backup, "latest.pt")
    shutil.copy2(snap, old + ".tmp")
    if os.path.exists(old):
        os.replace(old, os.path.join(backup, "latest.prev.pt"))
        if os.path.exists(old + ".sha256"):
            os.replace(old + ".sha256", os.path.join(backup, "latest.prev.pt.sha256"))
    os.replace(old + ".tmp", old)
    with open(old + ".sha256", "w", encoding="utf-8") as f:
        f.write(want)
    for f in ("best.pt", "best.pt.sha256"):
        if os.path.exists(os.path.join(work, f)):
            shutil.copy2(os.path.join(work, f), os.path.join(backup, f))
    have = {f for f in os.listdir(os.path.join(work, "data")) if keep_data(f)} if os.path.isdir(os.path.join(work, "data")) else set()
    for f in have:
        src, dst = os.path.join(work, "data", f), os.path.join(backup, "data", f)
        if os.path.isfile(src) and (not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src)):
            shutil.copy2(src, dst)
    for f in os.listdir(os.path.join(backup, "data")):
        if keep_data(f) and f not in have:
            os.remove(os.path.join(backup, "data", f))
    if os.path.exists(os.path.join(work, f"{name}.log")):
        shutil.copy2(os.path.join(work, f"{name}.log"), os.path.join(backup, f"{name}.log"))
    os.remove(snap)
    say(f"zaxiraga yozildi: {backup}")
    return True

def on_signal(proc: subprocess.Popen) -> threading.Event:
    stopped = threading.Event()
    def stop(signum, frame) -> None:
        say(f"to'xtatish signali ({signum}): trening to'xtatilib, zaxira yoziladi")
        stopped.set()
        proc.terminate()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, stop)
    return stopped

def start_syncer(args) -> tuple[threading.Event, threading.Thread]:
    done = threading.Event()
    def loop() -> None:
        while not done.wait(args.sync_min * 60):
            sync(args.work, args.backup, args.name)
    syncer = threading.Thread(target=loop, daemon=True)
    syncer.start()
    return done, syncer

def train(args, extra: list[str]) -> int:
    cmd = [sys.executable, "-u", "train.py", "--ckpt-dir", args.work, "--log-dir", "none"]
    if args.hours is not None:
        cmd += ["--hours", str(args.hours)]
    if args.tablebase:
        cmd += ["--tablebase", tablebase(args.tablebase)]
    if args.av_shards:
        cmd += ["--av-files", *av_shards(args.av_shards, os.path.join(args.work, "av"))]
    say("trening: " + " ".join(cmd[2:] + extra))
    proc = subprocess.Popen(cmd + extra, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    stopped = on_signal(proc)
    done, syncer = start_syncer(args)
    with open(os.path.join(args.work, f"{args.name}.log"), "a", encoding="utf-8") as log:
        for raw in proc.stdout:
            for line in raw.replace("\r", "\n").splitlines():
                log.write(line + "\n")
                if SHOW.search(line):
                    print(line[:460], flush=True)
            log.flush()
    code = proc.wait()
    done.set()
    syncer.join()
    sync(args.work, args.backup, args.name)
    return 143 if stopped.is_set() else code

def measure(args) -> None:
    final = os.path.join(args.work, "final.pt")
    sh([sys.executable, os.path.join(ROOT, "tools", "ema.py"), os.path.join(args.work, "latest.pt"), final])
    if args.backup:
        shutil.copy2(final, os.path.join(args.backup, "final.pt"))
    if not args.olchov:
        return
    lines = []
    for other in args.compare:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "duel.py"), final, other, str(args.duel_games)],
                           cwd=ROOT, capture_output=True, text=True)
        lines += [f"== {os.path.basename(other)} ga qarshi", r.stdout.strip(), r.stderr.strip()[-2000:] if r.returncode else ""]
    r = subprocess.run([sys.executable, "evaluate.py", "--ckpt", final, "--opponents", "sf1700", "sf2000", "sf2400",
                        "--games", str(args.ladder_games), "--sims", "0"], cwd=ROOT, capture_output=True, text=True)
    lines += ["== Stockfish zinapoyasi", r.stdout.strip(), r.stderr.strip()[-2000:] if r.returncode else ""]
    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    for d in filter(None, (args.work, args.backup)):
        with open(os.path.join(d, "natija.txt"), "w", encoding="utf-8") as f:
            f.write(text)

def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(usage="python tools/run.py NOM [sozlamalar] -- [train.py sozlamalari]")
    p.add_argument("name", metavar="NOM")
    p.add_argument("--backup", default=None, metavar="PAPKA",
                   help="doimiy saqlanadigan papka (Drive, /kaggle/working, network volume, server diski)")
    p.add_argument("--work", default=None, metavar="PAPKA", help="tez lokal disk (standart: runs/NOM)")
    p.add_argument("--hours", type=float, default=None, help="jami trening vaqti (--teacher-plan bo'lsa shart emas)")
    p.add_argument("--sync-min", type=float, default=10.0, help="zaxiraga yozish oralig'i, daqiqa")
    p.add_argument("--tablebase", default=None, metavar="FAYL", help="yo'q bo'lsa .zst dan ochiladi yoki yaratiladi")
    p.add_argument("--ustoz", default=None, metavar="PAPKA", help="ustoz darslarini ish papkasiga nusxalash")
    p.add_argument("--av-shards", nargs="*", default=[], metavar="ID", help="ChessBench bo'laklari: 00000 00001")
    p.add_argument("--rebuild", action="store_true", help="Rust dvigatelini qayta qurish")
    p.add_argument("--olchov", action="store_true", help="oxirida duel va Stockfish zinapoyasi")
    p.add_argument("--compare", nargs="*", default=[], metavar="MODEL", help="duel raqiblari (.pt)")
    p.add_argument("--duel-games", type=int, default=400)
    p.add_argument("--ladder-games", type=int, default=100)
    args = p.parse_args(argv)
    args.work = os.path.abspath(args.work or os.path.join(ROOT, "runs", args.name))
    args.backup = os.path.abspath(args.backup) if args.backup else None
    os.makedirs(os.path.join(args.work, "data"), exist_ok=True)
    if args.backup:
        os.makedirs(args.backup, exist_ok=True)
    setup(args.rebuild)
    say("zaxiradan tiklandi" if restore(args.work, args.backup, args.name) else "yangi yugurish")
    if args.ustoz and not os.path.isdir(os.path.join(args.work, "data", "valid")):
        say(f"ustoz darslari nusxalanmoqda: {args.ustoz}")
        shutil.copytree(args.ustoz, os.path.join(args.work, "data"), dirs_exist_ok=True)
    code = train(args, extra)
    if code:
        say(f"trening {code} kodi bilan tugadi; xuddi shu buyruq bilan davom ettiring")
        sys.exit(code)
    measure(args)
    say(f"{args.name} tugadi")

if __name__ == "__main__":
    main()
