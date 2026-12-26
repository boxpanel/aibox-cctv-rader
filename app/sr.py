# -*- coding: utf-8 -*-
"""车牌小图超分辨率（Real-ESRGAN general x4v3，ONNX / CPU）。

只处理很小的车牌 ROI：先限制输入尺寸控制耗时，再 4 倍放大。
通用超分对字符有「脑补」风险，因此识别阶段只把它作为候选之一，
和原图/增强图一起打分，不会让原有结果变差。
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "realesr_general_x4v3.onnx"
MAX_INPUT = 256  # 超过这个边长先缩小，控制 CPU 耗时

_session = None
_input_name = ""
_failed = False
_lock = threading.Lock()


def available() -> bool:
    return MODEL_PATH.exists()


def _get():
    global _session, _input_name, _failed
    if _session is not None or _failed:
        return _session
    with _lock:
        if _session is not None or _failed:
            return _session
        if not available():
            _failed = True
            return None
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
            _session = sess
            _input_name = sess.get_inputs()[0].name
            log.info("超分模型加载完成（%s）", MODEL_PATH.name)
        except Exception as exc:
            _failed = True
            log.warning("超分模型加载失败，跳过超分候选: %s", exc)
    return _session


def upscale(bgr: np.ndarray, max_input: int = MAX_INPUT):
    """4 倍超分；失败返回 None。"""
    sess = _get()
    if sess is None or bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > max_input:
        s = max_input / max(h, w)
        bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]
    if w < 8 or h < 6:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = rgb.transpose(2, 0, 1)[None]
    try:
        y = sess.run(None, {_input_name: x})[0][0]
    except Exception as exc:
        log.debug("超分推理失败: %s", exc)
        return None
    out = np.clip(y.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
