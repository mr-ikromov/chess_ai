from __future__ import annotations

import pytest
import safety
from safety import ThermalGuard

class _Temps:
    def __init__(self, monkeypatch, gpu=None, cpu=None):
        self.gpu, self.cpu = gpu, cpu
        monkeypatch.setattr(safety, "gpu_temperature", lambda: self.gpu)
        monkeypatch.setattr(safety, "cpu_temperature", lambda: self.cpu)

def test_cool_system_does_not_pause(monkeypatch):
    _Temps(monkeypatch, gpu=50, cpu=40)
    g = ThermalGuard(gpu_max=84, gpu_resume=70)
    assert g.wait_if_hot(max_wait=0.1) == 0.0

def test_missing_sensors_never_pause(monkeypatch):
    _Temps(monkeypatch, gpu=None, cpu=None)
    g = ThermalGuard()
    assert g.temps() == (None, None)
    assert g.wait_if_hot(max_wait=0.1) == 0.0

def test_hot_gpu_pauses_until_cooled(monkeypatch):
    _Temps(monkeypatch, gpu=90, cpu=40)
    logs = []
    g = ThermalGuard(gpu_max=84, gpu_resume=70, check_seconds=0.01, log=logs.append)
    calls = {"n": 0}
    original = safety.gpu_temperature
    def cooling():
        calls["n"] += 1
        return 90 if calls["n"] < 4 else 60
    monkeypatch.setattr(safety, "gpu_temperature", cooling)
    waited = g.wait_if_hot(max_wait=5.0)
    assert waited > 0.0
    assert any("PAUZA" in m for m in logs)
    assert any("Normallashdi" in m for m in logs)
    assert original is not None

def test_hot_cpu_also_pauses(monkeypatch):
    _Temps(monkeypatch, gpu=50, cpu=99)
    logs = []
    g = ThermalGuard(cpu_max=95, cpu_resume=80, check_seconds=0.01, log=logs.append)
    waited = g.wait_if_hot(max_wait=0.05)
    assert waited > 0.0
    assert any("max_wait" in m for m in logs), "buzuq sensorda ogohlantirish berilmadi"

def test_stuck_sensor_does_not_block_forever(monkeypatch):
    _Temps(monkeypatch, gpu=95, cpu=40)
    logs = []
    g = ThermalGuard(gpu_max=84, gpu_resume=70, check_seconds=0.01, log=logs.append)
    waited = g.wait_if_hot(max_wait=0.05)
    assert waited < 5.0

def test_periodic_check_respects_interval(monkeypatch):
    _Temps(monkeypatch, gpu=50, cpu=40)
    g = ThermalGuard()
    assert g.periodic_check(min_interval=0.0) == 0.0
    assert g.periodic_check(min_interval=1000.0) == 0.0

def test_temperature_readers_never_raise(monkeypatch):
    monkeypatch.setattr(safety, "_NVML_FAILED_AT", 0.0)
    assert safety.gpu_temperature() is None or isinstance(safety.gpu_temperature(), int)
    assert safety.cpu_temperature() is None or isinstance(safety.cpu_temperature(), int)

def test_gpu_temperature_via_pynvml(monkeypatch):
    import types
    calls = {"init": 0}
    fake = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: calls.__setitem__("init", calls["init"] + 1),
        nvmlDeviceGetCount=lambda: 3,
        nvmlDeviceGetHandleByIndex=lambda i: f"h{i}",
        nvmlDeviceGetTemperature=lambda h, k: {"h0": 55, "h1": 71, "h2": 63}[h],
    )
    monkeypatch.setitem(__import__("sys").modules, "pynvml", fake)
    monkeypatch.setattr(safety, "_NVML_HANDLE", None)
    monkeypatch.setattr(safety, "_NVML_FAILED_AT", 0.0)
    assert safety.gpu_temperature() == 71
    assert safety.gpu_temperature() == 71
    assert calls["init"] == 1

def test_gpu_temperature_pynvml_failure_is_throttled(monkeypatch):
    import types
    boom = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("NVML yo'q")),
    )
    monkeypatch.setitem(__import__("sys").modules, "pynvml", boom)
    monkeypatch.setattr(safety, "_NVML_HANDLE", None)
    monkeypatch.setattr(safety, "_NVML_FAILED_AT", 0.0)
    monkeypatch.setattr(safety, "_gpu_temp_smi", lambda: None)
    assert safety.gpu_temperature() is None
    assert safety._NVML_FAILED_AT > 0.0, "xato vaqti eslab qolinmadi"
    assert safety._gpu_temp_pynvml() is None

def test_gpu_temperature_via_nvidia_smi(monkeypatch):
    import types
    import subprocess
    monkeypatch.setattr(safety, "_gpu_temp_pynvml", lambda: None)
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="61\n78\n55\n"),
    )
    assert safety.gpu_temperature() == 78

def test_nvidia_smi_missing_returns_none(monkeypatch):
    import subprocess
    monkeypatch.setattr(safety, "_gpu_temp_pynvml", lambda: None)
    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi yo'q")
    monkeypatch.setattr(subprocess, "run", boom)
    assert safety.gpu_temperature() is None

def test_nvidia_smi_nonzero_exit_returns_none(monkeypatch):
    import types
    import subprocess
    monkeypatch.setattr(safety, "_gpu_temp_pynvml", lambda: None)
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=1, stdout=""))
    assert safety.gpu_temperature() is None

def test_cpu_temperature_reads_hottest_sensor(monkeypatch):
    import types
    entry = types.SimpleNamespace(current=64.5)
    hot = types.SimpleNamespace(current=81.2)
    fake = types.SimpleNamespace(
        sensors_temperatures=lambda: {"coretemp": [entry, hot], "acpi": [entry]}
    )
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake)
    assert safety.cpu_temperature() == 81

def test_cpu_temperature_returns_none_when_psutil_fails(monkeypatch):
    import types
    fake = types.SimpleNamespace(
        sensors_temperatures=lambda: (_ for _ in ()).throw(OSError("sensor yo'q"))
    )
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake)
    assert safety.cpu_temperature() is None

def test_cpu_temperature_handles_empty_sensor_list(monkeypatch):
    import types
    monkeypatch.setitem(__import__("sys").modules, "psutil",
                        types.SimpleNamespace(sensors_temperatures=lambda: {}))
    assert safety.cpu_temperature() is None

def test_thermal_guard_rejects_resume_above_max():
    with pytest.raises(ValueError, match="gpu_resume"):
        ThermalGuard(gpu_max=50, gpu_resume=90)
    with pytest.raises(ValueError, match="gpu_resume"):
        ThermalGuard(gpu_max=84, gpu_resume=84)
    with pytest.raises(ValueError, match="cpu_resume"):
        ThermalGuard(cpu_max=95, cpu_resume=95)
