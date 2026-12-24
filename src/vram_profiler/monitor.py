"""GPU 메모리 샘플링."""
from __future__ import annotations

import shutil
import subprocess
import threading
import warnings
from dataclasses import dataclass


@dataclass
class Sample:
    memory_mb: float
    util_pct: float | None = None
    temp_c: float | None = None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None  # "[N/A]" 등


class NullBackend:
    def sample(self) -> Sample | None:
        return None

    def info(self) -> dict:
        return {"backend": "none"}


class NvidiaSmiBackend:
    def __init__(self, index: int = 0):
        self.index = index

    def _query(self, what: str) -> list[str]:
        out = subprocess.run(
            ["nvidia-smi", f"--id={self.index}", f"--query-gpu={what}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        return [v.strip() for v in out.split(",")]

    def sample(self) -> Sample | None:
        try:
            mem, util, temp = self._query("memory.used,utilization.gpu,temperature.gpu")
            used = _number(mem)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        return None if used is None else Sample(used, _number(util), _number(temp))

    def info(self) -> dict:
        try:
            name, driver, total = self._query("name,driver_version,memory.total")
        except (OSError, subprocess.SubprocessError, ValueError):
            return {"backend": "nvidia-smi"}
        return {"backend": "nvidia-smi", "gpu": name, "driver": driver, "total_mb": _number(total)}


def detect_backend(index: int = 0):
    if shutil.which("nvidia-smi"):
        backend = NvidiaSmiBackend(index)
        if backend.sample() is not None:
            return backend
    warnings.warn("nvidia-smi로 GPU를 조회할 수 없어 VRAM 없이 측정합니다", stacklevel=2)
    return NullBackend()


class Sampler:
    """with 블록 동안 별도 스레드에서 피크를 기록한다."""

    def __init__(self, backend, interval_s: float = 0.2):
        self.backend, self.interval_s = backend, interval_s
        self.samples: list[Sample] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _take(self) -> None:
        sample = self.backend.sample()
        if sample:
            self.samples.append(sample)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._take()

    def __enter__(self):
        self._take()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._take()

    def peak(self, attr: str) -> float | None:
        values = [getattr(s, attr) for s in self.samples if getattr(s, attr) is not None]
        return max(values) if values else None
