# -*- coding: utf-8 -*-
"""单目度量深度估计服务：Depth Anything V2 Metric Outdoor Small（ONNX / RKNN）。

模型输入固定 448×252（16:9，14 的整数倍），输出单位为米的深度图（越大越远，
模型训练上限 max_depth=80m）；GPU（CUDA EP）约 15–30ms/帧。

边缘（RK3588）部署时自动切换到同模型的小输入 RKNN 版本（280×154 / 224×126，
见 tools/rknn/convert_depth_lane.py），输入尺寸由 active_input_size() 决定；
没有 rknnlite 或没有 .rknn 文件时保持 ONNX 路径不变。

后台线程限频处理最新画面，把深度量化成 uint8（0=无效/天空，1..255 线性映射
0..MAX_M 米）写入共享状态，前端通过 /api/depth 拉取后反投影成米制点云，再按
车道标定在线估计一个全局尺度与车辆/车道对齐。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "depth_anything_v2_metric_outdoor_small" / "model.onnx"
IN_W, IN_H = 448, 252  # ONNX 模型固定输入尺寸
OUT_W, OUT_H = 224, 126  # 下发给前端的深度图尺寸
MAX_M = 80.0  # 模型 max_depth（米），uint8 255 对应 80m
MIN_INTERVAL = 0.07  # 提交限频（GPU 推理 ~15–30ms，~14Hz，兼顾新鲜度与显存/算力争用）
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# RK3588 NPU 用小输入模型（tools/rknn/convert_depth_lane.py 生成；转换时已写入
# ImageNet 均值/方差，运行时喂 uint8 RGB NHWC）。像素数仅为 448×252 的 38%/25%，
# 实测（12 帧）近景相对误差 7%/12.5%，前端在线 depthScale 会再校准全局尺度。
RKNN_MODELS = [
    (ROOT / "models" / "depth_metric_280x154_rk3588.rknn", (280, 154)),
    (ROOT / "models" / "depth_metric_224x126_rk3588.rknn", (224, 126)),
]


def _rknn_choice():
    """返回 (rknn 路径, (输入宽, 高)) 或 None（需要 rknnlite 可用且模型文件存在）。"""
    from .rknn_backend import available
    if not available():
        return None
    for path, size in RKNN_MODELS:
        if path.exists():
            return path, size
    return None


def model_ready() -> bool:
    return MODEL_PATH.exists() or _rknn_choice() is not None


def active_input_size() -> tuple[int, int]:
    """当前生效后端的输入尺寸（RKNN 用导出的小输入，ONNX 用 448×252）。"""
    choice = _rknn_choice()
    return choice[1] if choice else (IN_W, IN_H)


def sky_mask(small_bgr: np.ndarray) -> np.ndarray:
    """亮低饱和且与画面顶边连通的区域判为天空（度量模型对天空会给出 30m+ 的假距离）。"""
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) * (1.0 / 255.0)
    v = hsv[:, :, 2].astype(np.float32) * (1.0 / 255.0)
    like = ((v > 0.72) & (s < 0.28)).astype(np.uint8)
    n, lab = cv2.connectedComponents(like, connectivity=8)
    if n <= 1:
        return np.zeros(like.shape, bool)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[:2, :])] = True
    keep[0] = False
    return keep[lab]


class DepthEstimator:
    """度量深度模型封装（优先 RKNN NPU，其次 ONNX，线程内懒加载）。"""

    def __init__(self):
        self._sess = None
        self._in = ""
        self._rk = None
        self._rk_wh = (IN_W, IN_H)
        self._backend = ""

    def available(self) -> bool:
        return model_ready()

    def _load(self):
        if self._sess is not None or self._rk is not None:
            return
        choice = _rknn_choice()
        if choice is not None:
            from .rknn_backend import RknnRunner
            path, wh = choice
            try:
                self._rk = RknnRunner(path, core_env="CCTV_RKNN_DEPTH_CORES")
                self._rk_wh = wh
                self._backend = "rknn"
                log.info("深度模型已加载: %s (RKNN NPU %dx%d)", path.name, wh[0], wh[1])
                return
            except Exception as exc:
                log.warning("深度模型 RKNN 加载失败，回退 ONNX: %s", exc)
                self._rk = None
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 6
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        providers = []
        if "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                # onnxruntime-gpu 复用 PyTorch 自带的 CUDA/cuDNN 运行库
                import torch
                d = os.path.join(os.path.dirname(torch.__file__), "lib")
                if os.path.isdir(d):
                    os.add_dll_directory(d)
                providers.append("CUDAExecutionProvider")
            except Exception:
                providers = []
        providers.append("CPUExecutionProvider")
        try:
            self._sess = ort.InferenceSession(str(MODEL_PATH), so, providers=providers)
        except Exception as exc:
            if len(providers) > 1:
                log.warning("深度模型 GPU 推理不可用，回退 CPU: %s", exc)
                self._sess = ort.InferenceSession(str(MODEL_PATH), so,
                                                  providers=["CPUExecutionProvider"])
            else:
                raise
        self._in = self._sess.get_inputs()[0].name
        self._backend = "onnx"
        log.info("深度模型已加载: %s (%s)", MODEL_PATH.name, self._sess.get_providers()[0])

    def infer_meters(self, in_bgr) -> np.ndarray | None:
        """输入当前后端尺寸的 BGR 帧，返回 float32 度量深度（单位米，越大越远）。"""
        if not self.available():
            return None
        try:
            self._load()
            if self._rk is not None:
                rgb = cv2.cvtColor(in_bgr, cv2.COLOR_BGR2RGB)
                x = np.ascontiguousarray(rgb[None])  # NHWC uint8，均值/方差已在转换时写入
                out = self._rk.infer(x)[0]
                return np.asarray(out, dtype=np.float32).reshape(self._rk_wh[1], self._rk_wh[0])
            if in_bgr.shape[1] != IN_W or in_bgr.shape[0] != IN_H:
                # RKNN 加载失败回退 ONNX 时，入参可能是小输入尺寸，这里补一次缩放
                in_bgr = cv2.resize(in_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(in_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = (rgb - MEAN) / STD
            x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None])
            out = self._sess.run(None, {self._in: x})[0][0]
            return out.astype(np.float32)
        except Exception as exc:
            log.warning("深度估计失败: %s", exc)
            return None


class DepthService:
    """后台线程：接收最新画面 → 度量深度推理 → 天空/无效掩码 → 写入 state。"""

    def __init__(self):
        self._cond = threading.Condition()
        self._slot = None
        self._thread: threading.Thread | None = None
        self._last_submit = 0.0
        self._last: np.ndarray | None = None

    def ready(self) -> bool:
        """是否可以接受新帧（解码线程据此决定是否做缩放，避免白做功）。"""
        return model_ready() and time.time() - self._last_submit >= MIN_INTERVAL

    def submit(self, frame, ts: float) -> None:
        if frame is None or not model_ready():
            return
        now = time.time()
        if now - self._last_submit < MIN_INTERVAL:  # 限频，单槽只处理最新帧
            return
        self._last_submit = now
        try:
            small = cv2.resize(frame, active_input_size(), interpolation=cv2.INTER_AREA)
        except Exception:
            return
        with self._cond:
            self._slot = (small, float(ts))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True,
                                                name="depth3d")
                self._thread.start()
            self._cond.notify()

    def _loop(self):
        from .state import state
        est = DepthEstimator()
        try:
            est._load()
        except Exception as exc:
            log.warning("深度模型加载失败: %s", exc)
            return
        while True:
            with self._cond:
                while self._slot is None:
                    self._cond.wait()
                small, ts = self._slot
                self._slot = None
            pred = est.infer_meters(small)
            if pred is None:
                continue
            try:
                z = cv2.resize(pred, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
                sky = sky_mask(cv2.resize(small, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA))
            except Exception:
                continue
            valid = np.isfinite(z) & (z > 0.5) & (z < MAX_M) & ~sky
            z = np.where(valid, z, 0.0).astype(np.float32)
            if self._last is not None and self._last.shape == z.shape:
                # 轻量时间平滑（主要抑制闪烁），权重压在当前帧上，避免额外引入滞后；
                # 无效/天空像素直接置 0，不从邻帧拖影
                prev = self._last
                sm = prev * 0.15 + z * 0.85
                z = np.where(valid & (prev > 0), sm, z)
            self._last = z
            u8 = np.clip(np.round(z * (255.0 / MAX_M)), 0, 255).astype(np.uint8)
            u8[~valid] = 0
            state.set_depth(u8.tobytes(), OUT_W, OUT_H, ts)


service = DepthService()
