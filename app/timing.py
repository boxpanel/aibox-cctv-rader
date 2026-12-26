# -*- coding: utf-8 -*-
"""轻量分段计时：按时间窗口累计各段耗时并限频输出平均值，用于定位瓶颈。"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)


class SegmentTimer:
    """线程安全的分段计时器：add() 累计耗时，每 interval 秒输出一次均值。"""

    def __init__(self, tag: str, interval: float = 5.0):
        self.tag = tag
        self.interval = interval
        self._lock = threading.Lock()
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._last = time.perf_counter()

    def add(self, name: str, dt: float) -> None:
        with self._lock:
            self._sums[name] = self._sums.get(name, 0.0) + dt
            self._counts[name] = self._counts.get(name, 0) + 1
            now = time.perf_counter()
            if now - self._last < self.interval:
                return
            parts = [
                f"{k} {self._sums[k] / self._counts[k] * 1000:.1f}ms×{self._counts[k]}"
                for k in self._sums if self._counts.get(k)
            ]
            self._sums.clear()
            self._counts.clear()
            self._last = now
        if parts:
            log.info("%s分段耗时: %s", self.tag, " | ".join(parts))
