from __future__ import annotations

import os
import time
import torch
import shutil
import hashlib
import platform
import contextlib
import numpy as np

ALLOW_UNSAFE = False

def warn_low_disk(path: str, min_mb: float) -> None:
    try:
        free_mb = shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".").free / 1e6
        if free_mb < min_mb:
            print(f"        [OGOHLANTIRISH] disk kam ({free_mb:.0f}MB) — saqlash xavf ostida.")
    except Exception:
        pass

class CheckpointCorrupt(RuntimeError):
    pass

def _file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _write_with_digest(tmp: str, path: str) -> None:
    digest = _file_digest(tmp)
    tmp_sum = tmp + ".sha256"
    with open(tmp_sum, "w", encoding="utf-8") as f:
        f.write(digest)
    with contextlib.suppress(FileNotFoundError):
        os.remove(path + ".sha256")
    os.replace(tmp, path)
    os.replace(tmp_sum, path + ".sha256")

def _verify_digest(path: str) -> None:
    sidecar = path + ".sha256"
    if not os.path.exists(sidecar):
        return
    with open(sidecar, encoding="utf-8") as f:
        want = f.read().strip()
    got = _file_digest(path)
    if want and want != got:
        raise CheckpointCorrupt(
            f"'{os.path.basename(path)}' buzilgan (sha256 mos kelmadi). "
            f"Fayl Drive/disk sinxronizatsiyasida shikastlangan bo'lishi mumkin. "
            f"Yechim: shu faylni va uning .sha256 juftini o'chirib, oxirgi sog'lom "
            f"checkpointdan davom ettiring."
        )

def _prev_path(path: str) -> str:
    root, ext = os.path.splitext(path)
    return f"{root}.prev{ext}"

def save_ckpt(path: str, net, opt, meta: dict, ema=None, scaler=None,
    keep_prev: bool = False) -> None:
    warn_low_disk(path, 200)
    card = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "python": platform.python_version(),
        "n_params": sum(p.numel() for p in net.parameters()),
    }
    blob = {
        "model": net.state_dict(),
        "hparams": net.hparams,
        "opt": opt.state_dict() if opt else None,
        "meta": {**meta, "model_card": card},
    }
    if ema is not None:
        blob["ema"] = ema.state()
    if scaler is not None and scaler.is_enabled():
        blob["scaler"] = scaler.state_dict()
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    if keep_prev and os.path.exists(path):
        prev = _prev_path(path)
        for suffix in ("", ".sha256"):
            if os.path.exists(path + suffix):
                _link_or_copy(path + suffix, prev + suffix)
    _write_with_digest(tmp, path)

def _link_or_copy(src: str, dst: str) -> None:
    tmp = dst + ".tmp"
    with contextlib.suppress(FileNotFoundError):
        os.remove(tmp)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def load_ckpt(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint topilmadi: {path}")
    _verify_digest(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        if not ALLOW_UNSAFE:
            raise RuntimeError(
                f"Checkpoint weights_only=True bilan yuklanmadi ({e}). Ishonchsiz "
                f"checkpoint kod bajarilishi xavfini tug'diradi. Manbaga ishonsangiz "
                f"--allow-unsafe-ckpt bilan qayta ishga tushiring."
            ) from e
        return torch.load(path, map_location="cpu", weights_only=False)

def find_resume(ckpt_dir: str, quarantine: bool = True) -> tuple[dict, str] | None:
    latest = os.path.join(ckpt_dir, "latest.pt")
    found = [p for p in (latest, _prev_path(latest), os.path.join(ckpt_dir, "best.pt"))
    if os.path.exists(p)]
    if not found:
        return None
    errors = []
    for path in found:
        try:
            ck = load_ckpt(path)
            if not isinstance(ck, dict) or "model" not in ck or "hparams" not in ck:
                raise CheckpointCorrupt("ichida model yo'q")
            if errors and ck.get("meta", {}).get("iter", 0) == 0:
                raise CheckpointCorrupt("hali o'qitilmagan boshlang'ich model")
            if errors and quarantine:
                for bad in found[:len(errors)]:
                    os.replace(bad, bad + ".buzuq")
            if errors:
                print(f"OGOHLANTIRISH: {'; '.join(errors)}\n"
                      f"  Shuning uchun {os.path.basename(path)} dan davom etiladi.")
            elif path != latest:
                print(f"OGOHLANTIRISH: latest.pt yo'q, {os.path.basename(path)} dan davom etiladi.")
            return ck, path
        except Exception as e:
            errors.append(f"{os.path.basename(path)} o'qilmadi ({str(e).splitlines()[0][:120]})")
    raise SystemExit(
        "Trening TO'XTATILDI: checkpointlar bor, lekin hech biri o'qilmadi.\n  "
        + "\n  ".join(errors)
        + f"\n  Yechim: zaxira nusxani tiklang, yoki boshqa --ckpt-dir bering. "
          f"Noldan boshlash uchun {ckpt_dir} papkasini o'zingiz bo'shating."
    )

class SaveGuard:
    def __init__(self, limit: int = 5, retries: int = 2, delay: float = 3.0) -> None:
        self.limit = limit
        self.retries = retries
        self.delay = delay
        self.consecutive = 0

    def __call__(self, what: str, fn, *a, **kw) -> bool:
        last = None
        for attempt in range(self.retries + 1):
            try:
                fn(*a, **kw)
                if self.consecutive:
                    print(f"        [TIKLANDI] {what} saqlandi "
                          f"({self.consecutive} muvaffaqiyatsiz urinishdan keyin).")
                self.consecutive = 0
                return True
            except Exception as e:
                last = e
                if attempt < self.retries:
                    time.sleep(self.delay)
        self.consecutive += 1
        print(f"        [OGOHLANTIRISH] {what} saqlanmadi ({last}); "
              f"ketma-ket {self.consecutive}/{self.limit}. Trening davom etadi, "
              f"lekin progress diskda yangilanmadi.")
        if self.consecutive >= self.limit:
            raise SystemExit(
                f"{what} ketma-ket {self.consecutive} marta saqlanmadi: {last}\n"
                f"  Sabab: disk to'lgan, Drive uzilgan yoki papka yozib bo'lmaydigan.\n"
                f"  Yechim: `df -h` bilan joyni tekshiring, Drive'ni qayta ulang "
                f"(drive.mount(..., force_remount=True)), so'ng shu buyruqni qayta "
                f"ishga tushiring — oxirgi saqlangan iteratsiyadan davom etadi."
            )
        return False
