# -*- coding: utf-8 -*-
"""设备资源占用采样：CPU / 内存 / 硬盘 / NPU 使用率（供页面实时展示）。

Linux 直接读 /proc 与瑞芯微 debugfs/sysfs（板端不额外装 psutil）；Windows 用
ctypes 调系统 API。取不到的项返回 None，前端显示为 "--"。
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
_CACHE_TTL = 0.5

_lock = threading.Lock()
_prev_cpu: tuple[int, int] | None = None
_cache_at = 0.0
_cache: dict = {}
_npu_warned = False


def _cpu_linux() -> float | None:
    global _prev_cpu
    try:
        with open("/proc/stat", encoding="utf-8") as f:
            parts = f.readline().split()
        if not parts or parts[0] != "cpu":
            return None
        vals = [int(v) for v in parts[1:]]
    except (OSError, ValueError):
        return None
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    total = sum(vals)
    prev, _prev_cpu = _prev_cpu, (total, idle)
    if prev is None:
        return None
    dt, di = total - prev[0], idle - prev[1]
    if dt <= 0:
        return None
    return round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1)


def _cpu_windows() -> float | None:
    global _prev_cpu
    try:
        import ctypes
        from ctypes import wintypes

        class FILETIME(ctypes.Structure):
            _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

        idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        to_int = lambda ft: (ft.hi << 32) | ft.lo
        idl, ker, usr = to_int(idle), to_int(kernel), to_int(user)
    except Exception:
        return None
    total = ker + usr  # kernel 时间已包含 idle
    prev, _prev_cpu = _prev_cpu, (total, idl)
    if prev is None:
        return None
    dt, di = total - prev[0], idl - prev[1]
    if dt <= 0:
        return None
    return round(max(0.0, min(100.0, (1.0 - di / dt) * 100.0)), 1)


def _mem_info_linux() -> dict:
    """内存占用：百分比 + 已用 / 总容量（GB，保留 2 位小数）。"""
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key.strip()] = int(rest.split()[0])
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable")
        if avail is None:
            avail = info.get("MemFree", 0) + info.get("Buffers", 0) + info.get("Cached", 0)
    except (OSError, ValueError, IndexError):
        return {"mem": None}
    if total <= 0:
        return {"mem": None}
    used = max(0, total - avail)
    mb_gb = 1024 * 1024  # kB → GB
    return {
        "mem": round(used / total * 100.0, 1),
        "mem_used_gb": round(used / mb_gb, 2),
        "mem_total_gb": round(total / mb_gb, 2),
    }


def _mem_info_windows() -> dict:
    try:
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return {"mem": None}
        total = int(ms.ullTotalPhys)
        avail = int(ms.ullAvailPhys)
    except Exception:
        return {"mem": None}
    if total <= 0:
        return {"mem": None}
    used = max(0, total - avail)
    gb = 1024 ** 3
    return {
        "mem": round(used / total * 100.0, 1),
        "mem_used_gb": round(used / gb, 2),
        "mem_total_gb": round(total / gb, 2),
    }


def _disk_info() -> dict:
    """系统盘使用情况：占用百分比 + 已用 / 剩余 / 总容量（GB，保留 1 位小数）。"""
    try:
        usage = shutil.disk_usage(str(ROOT))
    except OSError:
        return {"disk": None}
    if usage.total <= 0:
        return {"disk": None}
    gb = 1024 ** 3
    return {
        "disk": round(usage.used / usage.total * 100.0, 1),
        "disk_used_gb": round(usage.used / gb, 1),
        "disk_free_gb": round(usage.free / gb, 1),
        "disk_total_gb": round(usage.total / gb, 1),
    }


def _npu() -> float | None:
    """瑞芯微 NPU 负载：优先 debugfs 的 rknpu/load，其次 devfreq 的 *npu*/load。"""
    paths = ["/sys/kernel/debug/rknpu/load"]
    try:
        paths += sorted(str(p) for p in Path("/sys/class/devfreq").glob("*npu*/load"))
    except OSError:
        pass
    global _npu_warned
    for path in paths:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
        except PermissionError:
            if not _npu_warned:
                _npu_warned = True
                log.warning("无权限读取 %s（NPU 使用率将显示 --，请以 root 运行服务）", path)
            continue
        except OSError:
            continue
        nums = [int(n) for n in re.findall(r"(\d+)\s*%", text)]
        if not nums:
            nums = [int(n) for n in re.findall(r"(\d+)\s*@", text)]
        if nums:
            return round(sum(nums) / len(nums), 1)
    return None


def snapshot() -> dict:
    """返回 {cpu, mem, disk, npu} 使用率（百分比，取不到为 None），0.5 秒内复用缓存。"""
    global _cache_at, _cache
    with _lock:
        now = time.monotonic()
        if _cache and now - _cache_at < _CACHE_TTL:
            return _cache
        win = os.name == "nt"
        _cache = {
            "cpu": _cpu_windows() if win else _cpu_linux(),
            "npu": _npu(),
        }
        _cache.update(_mem_info_windows() if win else _mem_info_linux())
        _cache.update(_disk_info())
        _cache_at = now
        return _cache
