"""Background sampler for CPU/RAM (this process + children) and NVIDIA GPU usage."""

from __future__ import annotations

import shutil
import subprocess
import threading
from types import TracebackType

import psutil

from clipper.schemas.usage import ResourceStats


def _query_gpu(nvidia_smi: str) -> tuple[float, float] | None:
    try:
        out = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[0] if out.strip() else ""
    try:
        util_s, mem_s = (part.strip() for part in first.split(","))
        return float(util_s), float(mem_s)
    except ValueError:
        return None


class ResourceMonitor:
    """Context manager: ``with ResourceMonitor() as mon: ...; mon.stats``."""

    def __init__(self, interval_s: float = 1.0, gpu: bool = True) -> None:
        self.interval_s = interval_s
        self._nvidia_smi = shutil.which("nvidia-smi") if gpu else None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu: list[float] = []
        self._rss: list[float] = []
        self._gpu_util: list[float] = []
        self._gpu_mem: list[float] = []
        self.stats = ResourceStats()

    def _sample(self, proc: psutil.Process) -> None:
        try:
            procs = [proc, *proc.children(recursive=True)]
        except psutil.Error:
            procs = [proc]
        cpu = 0.0
        rss = 0.0
        for p in procs:
            try:
                cpu += p.cpu_percent(interval=None)
                rss += p.memory_info().rss
            except psutil.Error:
                continue
        self._cpu.append(cpu)
        self._rss.append(rss / (1024 * 1024))
        if self._nvidia_smi:
            gpu = _query_gpu(self._nvidia_smi)
            if gpu is not None:
                self._gpu_util.append(gpu[0])
                self._gpu_mem.append(gpu[1])

    def _loop(self) -> None:
        proc = psutil.Process()
        proc.cpu_percent(interval=None)
        while not self._stop.wait(self.interval_s):
            self._sample(proc)

    def __enter__(self) -> ResourceMonitor:
        self._thread = threading.Thread(target=self._loop, name="resource-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.stats = ResourceStats(
            cpu_percent_avg=sum(self._cpu) / len(self._cpu) if self._cpu else None,
            cpu_percent_max=max(self._cpu) if self._cpu else None,
            rss_mb_max=max(self._rss) if self._rss else None,
            gpu_util_avg=sum(self._gpu_util) / len(self._gpu_util) if self._gpu_util else None,
            gpu_mem_mb_max=max(self._gpu_mem) if self._gpu_mem else None,
            samples=len(self._cpu),
        )
