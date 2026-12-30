# -*- coding: utf-8 -*-
"""轻量分段计时：按时间窗口累计各段耗时并限频输出平均值，用于定位瓶颈。"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger(__name__)


class WindowFps:
    """真实时间窗口帧率：统计窗口内完成的帧数，按窗口真实经过时间折算。

    与 1/dt 的 EWMA 不同，检测结果脉冲式到达（多个结果被同一时刻连续消费）时
    不会被放大成瞬时高帧率；长时间没有新帧时 poll() 会把显示值归零。
    """

    def __init__(self, window: float = 1.0):
        self.window = max(0.2, float(window))
        self._start = time.perf_counter()
        self._count = 0
        self.value = 0.0

    def reset(self) -> None:
        self._start = time.perf_counter()
        self._count = 0
        self.value = 0.0

    def tick(self) -> float:
        """记录完成一帧，返回当前窗口帧率（跨过窗口边界时刷新）。"""
        now = time.perf_counter()
        self._count += 1
        elapsed = now - self._start
        if elapsed >= self.window:
            self.value = self._count / elapsed
            self._start = now
            self._count = 0
        return self.value

    def poll(self) -> float:
        """不记录帧，仅检查窗口：窗口内没有完成帧则归零。"""
        now = time.perf_counter()
        elapsed = now - self._start
        if elapsed >= self.window:
            self.value = (self._count / elapsed) if self._count else 0.0
            self._start = now
            self._count = 0
        return self.value


class SegmentTimer:
    """线程安全的分段计时器：add() 累计耗时，每 interval 秒输出一次均值。"""

    def __init__(self, tag: str, interval: float = 5.0):
        self.tag = tag
        self.interval = interval
        self._lock = threading.Lock()
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._avg: dict[str, float] = {}
        self._last = time.perf_counter()

    def snapshot(self) -> dict[str, float]:
        """返回各段耗时的长期均值(ms)，供页面展示；无样本的段不返回。"""
        with self._lock:
            return {k: round(v * 1000.0, 2) for k, v in self._avg.items()}

    def add(self, name: str, dt: float) -> None:
        with self._lock:
            self._sums[name] = self._sums.get(name, 0.0) + dt
            self._counts[name] = self._counts.get(name, 0) + 1
            # 长期均值单独维护：日志窗口每 interval 秒清零，不能用于页面展示
            old = self._avg.get(name)
            self._avg[name] = dt if old is None else old + (dt - old) * 0.1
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
