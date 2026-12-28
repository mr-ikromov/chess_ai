from __future__ import annotations

import time
import subprocess
from collections.abc import Callable

_NVML_HANDLE = None
_NVML_FAILED_AT = 0.0
_NVML_RETRY_SEC = 120.0

def _gpu_temp_pynvml() -> int | None:
    global _NVML_HANDLE, _NVML_FAILED_AT
    if _NVML_FAILED_AT and (time.time() - _NVML_FAILED_AT) < _NVML_RETRY_SEC:
        return None
    try:
        import pynvml
        if _NVML_HANDLE is None:
            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            _NVML_HANDLE = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
        temps = [
            int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
            for h in _NVML_HANDLE
        ]
        _NVML_FAILED_AT = 0.0
        return max(temps) if temps else None
    except Exception:
        _NVML_FAILED_AT = time.time()
        _NVML_HANDLE = None
        return None

def _gpu_temp_smi() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode == 0 and out.stdout.strip():
            vals = [int(x) for x in out.stdout.strip().splitlines() if x.strip()]
            return max(vals) if vals else None
    except Exception:
        pass
    return None

def gpu_temperature() -> int | None:
    t = _gpu_temp_pynvml()
    return t if t is not None else _gpu_temp_smi()

def cpu_temperature() -> int | None:
    try:
        import psutil
        temps = psutil.sensors_temperatures()
        vals = [e.current for entries in temps.values() for e in entries if e.current is not None]
        return int(max(vals)) if vals else None
    except Exception:
        return None

class ThermalGuard:
    def __init__(self, gpu_max: int = 84, gpu_resume: int = 70, cpu_max: int = 95, cpu_resume: int = 80, check_seconds: float = 20.0, log: Callable[[str], None] = print,) -> None:
        if gpu_resume >= gpu_max:
            raise ValueError(
                f"gpu_resume ({gpu_resume}) gpu_max ({gpu_max}) dan kichik bo'lishi kerak — "
                f"aks holda termal himoya jim o'chadi."
            )
        if cpu_resume >= cpu_max:
            raise ValueError(
                f"cpu_resume ({cpu_resume}) cpu_max ({cpu_max}) dan kichik bo'lishi kerak — "
                f"aks holda termal himoya jim o'chadi."
            )
        self.gpu_max = gpu_max
        self.gpu_resume = gpu_resume
        self.cpu_max = cpu_max
        self.cpu_resume = cpu_resume
        self.check_seconds = check_seconds
        self.log = log
        self._last_check = 0.0

    def temps(self) -> tuple[int | None, int | None]:
        return gpu_temperature(), cpu_temperature()

    def _too_hot(self) -> bool:
        g, c = self.temps()
        return (g is not None and g >= self.gpu_max) or (c is not None and c >= self.cpu_max)

    def _cooled(self) -> bool:
        g, c = self.temps()
        ok_g = g is None or g <= self.gpu_resume
        ok_c = c is None or c <= self.cpu_resume
        return ok_g and ok_c

    def wait_if_hot(self, max_wait: float = 1800.0) -> float:
        if not self._too_hot():
            return 0.0
        g, c = self.temps()
        self.log(f"[XAVFSIZLIK] Harorat yuqori (GPU={g}C CPU={c}C) — PAUZA...")
        t0 = time.time()
        while not self._cooled():
            if time.time() - t0 > max_wait:
                self.log(
                    f"[XAVFSIZLIK] max_wait ({max_wait:.0f}s) oshib ketdi — "
                    f"sensor buzuq bo'lishi mumkin; davom etamiz."
                )
                break
            time.sleep(self.check_seconds)
        self.log(f"[XAVFSIZLIK] Normallashdi ({time.time() - t0:.0f}s).")
        return time.time() - t0

    def periodic_check(self, min_interval: float = 30.0) -> float:
        now = time.time()
        if now - self._last_check < min_interval:
            return 0.0
        self._last_check = now
        return self.wait_if_hot()
