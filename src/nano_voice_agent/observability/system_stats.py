"""CPU, GPU, memory and disk usage sampled every few seconds for the dashboard's System tab.

Kept cheap on purpose: the /proc files stay open and are re-read with one pread each, the GPU is
read through NVML in-process (no nvidia-smi subprocess), and each sample is a handful of integer
sums. It runs on the event loop because none of these reads block.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import time
from collections import deque

INTERVAL_SEC = 2.0
HISTORY_SEC = 5 * 60
_SECTOR_BYTES = 512  # /proc/diskstats always counts 512-byte sectors

_samples: deque[list] = deque(maxlen=int(HISTORY_SEC / INTERVAL_SEC))
_mem_total_gb: float | None = None
_has_gpu = False


def cpu_times(stat: bytes) -> tuple[int, int]:
    """(busy, total) jiffies from the aggregate cpu line of /proc/stat."""
    fields = [int(x) for x in stat.split(b"\n", 1)[0].split()[1:]]
    # user nice system idle iowait irq softirq steal; guest time is already inside user and nice
    total = sum(fields[:8])
    return total - fields[3] - fields[4], total


def mem_kb(meminfo: bytes) -> tuple[int, int]:
    """(total, available) kB from /proc/meminfo."""
    values = {}
    for line in meminfo.splitlines():
        key, _, rest = line.partition(b":")
        if key in (b"MemTotal", b"MemAvailable"):
            values[key] = int(rest.split()[0])
            if len(values) == 2:
                break
    return values[b"MemTotal"], values[b"MemAvailable"]


def disk_sectors(diskstats: bytes, disks: frozenset[bytes]) -> tuple[int, int]:
    """(read, written) sectors summed over whole physical disks, so partitions are not counted twice."""
    read = written = 0
    for line in diskstats.splitlines():
        fields = line.split()
        if fields[2] in disks:
            read += int(fields[5])
            written += int(fields[9])
    return read, written


def physical_disks() -> frozenset[bytes]:
    """Block devices backed by hardware: skips loop, device-mapper, zram and ram disks."""
    return frozenset(
        name.encode()
        for name in os.listdir("/sys/block")
        if os.path.exists(f"/sys/block/{name}/device")
    )


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _open_gpu():
    """A function returning the first NVIDIA GPU's busy %, or None when there is no NVML."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    handle = ctypes.c_void_p()
    if nvml.nvmlInit_v2() != 0 or nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
        return None
    rates = _Utilization()
    get = nvml.nvmlDeviceGetUtilizationRates

    def read() -> int | None:
        return rates.gpu if get(handle, ctypes.byref(rates)) == 0 else None

    return read


def snapshot(after_ms: int) -> dict:
    """Samples newer than after_ms, each [epoch ms, cpu %, gpu %, memory GB, read MB/s, write MB/s]."""
    return {
        "available": _mem_total_gb is not None,
        "interval_sec": INTERVAL_SEC,
        "history_sec": HISTORY_SEC,
        "mem_total_gb": _mem_total_gb,
        "gpu": _has_gpu,
        "samples": [sample for sample in _samples if sample[0] > after_ms],
    }


async def run_sampler() -> None:
    """Sample forever. Does nothing where /proc is missing (a Windows dev box)."""
    global _mem_total_gb, _has_gpu
    if not os.path.exists("/proc/stat"):
        return
    stat_fd = os.open("/proc/stat", os.O_RDONLY)
    mem_fd = os.open("/proc/meminfo", os.O_RDONLY)
    disk_fd = os.open("/proc/diskstats", os.O_RDONLY)
    disks = physical_disks()
    gpu = _open_gpu()
    _has_gpu = gpu is not None
    _mem_total_gb = round(mem_kb(os.pread(mem_fd, 4096, 0))[0] / 1048576, 2)

    prev_cpu = cpu_times(os.pread(stat_fd, 4096, 0))
    prev_disk = disk_sectors(os.pread(disk_fd, 65536, 0), disks)
    prev_at = time.monotonic()
    while True:
        await asyncio.sleep(INTERVAL_SEC)
        at = time.monotonic()
        busy, total = cpu_times(os.pread(stat_fd, 4096, 0))
        read, written = disk_sectors(os.pread(disk_fd, 65536, 0), disks)
        mem_total, mem_available = mem_kb(os.pread(mem_fd, 4096, 0))
        elapsed = at - prev_at
        ticks = total - prev_cpu[1]
        mb = _SECTOR_BYTES / 1e6 / elapsed
        _samples.append(
            [
                int(time.time() * 1000),
                round(100 * (busy - prev_cpu[0]) / ticks, 1) if ticks else 0.0,
                gpu() if gpu else None,
                round((mem_total - mem_available) / 1048576, 2),
                round((read - prev_disk[0]) * mb, 2),
                round((written - prev_disk[1]) * mb, 2),
            ]
        )
        prev_cpu, prev_disk, prev_at = (busy, total), (read, written), at
