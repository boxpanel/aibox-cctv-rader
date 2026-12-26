# -*- coding: utf-8 -*-
"""浏览器摄像头帧源：前端 getUserMedia 抓帧 → POST /api/camera/frame → 后端最新帧缓冲。

手机/电脑浏览器打开页面后，画面在本地预览（低延迟），检测走同一套 YOLO/跟踪/车牌/
雷达链路；后端的 CameraPipeline 从这个缓冲里取最新一帧分析。
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

MAX_FRAME_BYTES = 4 * 1024 * 1024


class CameraSource:
    def __init__(self):
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._seq = 0

    def push(self, data: bytes) -> bool:
        """接收一帧 JPEG → BGR，替换最新帧并唤醒等待中的管线。"""
        if not data or len(data) > MAX_FRAME_BYTES:
            return False
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return False
        with self._cond:
            self._frame = frame
            self._ts = time.time()
            self._seq += 1
            self._cond.notify_all()
        return True

    def wait_frame(self, last_seq: int, stop_event, timeout: float = 0.25):
        """等到一帧新画面；超时/停止返回 None。返回 (seq, frame, ts)。"""
        with self._cond:
            if self._seq == last_seq and not stop_event.is_set():
                self._cond.wait(timeout)
            if self._seq == last_seq or self._frame is None:
                return None
            return self._seq, self._frame, self._ts

    def reset(self):
        with self._cond:
            self._frame = None
            self._ts = 0.0
            self._seq = 0


camera_source = CameraSource()
