# -*- coding: utf-8 -*-
"""车道线 / 可行驶区模型（TwinLiteNet）+ 从画面自动估计地面标定。

- 模型：TwinLiteNet（BDD100K，极轻量），输出可行驶区与车道线两张分割掩码；
- 自动标定：用车道路线求消失点与车道斜率，结合标准车道宽 3.5m 推出相机高度，
  得到图像像素 ↔ 地面坐标（X 前向米 / Y 横向米）的投影参数：
      X = f * h / (v - v_h)
      Y = (u - u_h) * h / (v - v_h)
  固定机位连续多帧稳定后锁定；
- 结果写入共享状态，前端通过 /api/roadseg 拉取并在 3D 场景中重建真实道路。
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "twinlitenet.onnx"
# RK3588 NPU 模型（tools/rknn/convert_depth_lane.py 生成；转换时已把 RGB/255 写入模型，
# 运行时喂 uint8 RGB NHWC）；存在且 rknnlite 可用时优先于 ONNX。
RKNN_PATH = Path(__file__).resolve().parent.parent / "models" / "twinlitenet_rk3588.rknn"
IN_W, IN_H = 640, 360      # TwinLiteNet 固定输入
OUT_W, OUT_H = 160, 90     # 输出/前端掩码分辨率
LANE_WIDTH_M = 3.5         # 标准车道宽假设
FOCAL_RATIO = 0.9          # 水平焦距 / 画面宽度（约 58° 水平视场）
DEFAULT_CAM_H = 6.0        # 无法由车道间距估计时的默认相机高度（米）
MIN_INTERVAL = 0.06        # 推理限频 ~16Hz（GPU 单帧 ~6–14ms；画面在动，更新要跟上）


def _rknn_path():
    """需要 rknnlite 可用且 .rknn 文件存在；否则返回 None 走 ONNX。"""
    from .rknn_backend import available
    if available() and RKNN_PATH.exists():
        return RKNN_PATH
    return None


def model_ready() -> bool:
    return MODEL_PATH.exists() or _rknn_path() is not None


# ---------------------------------------------------------------------------
# 自动地面标定
# ---------------------------------------------------------------------------
def _vp_from_segments(segs, W: int, H: int):
    """由车道线段 x=a*y+b 的集合求消失点（两两求交取中位数，再最小二乘细化）。"""
    pts = []
    n = len(segs)
    for i in range(n):
        a1, b1 = segs[i]
        for j in range(i + 1, n):
            a2, b2 = segs[j]
            da = a1 - a2
            if abs(da) < 0.12:
                continue
            y = (b2 - b1) / da
            x = a1 * y + b1
            if -0.6 * H <= y <= 0.9 * H and -0.8 * W <= x <= 1.8 * W:
                pts.append((x, y))
    if len(pts) < 2:
        return None
    vp = np.median(np.asarray(pts, dtype=float), axis=0)
    for _ in range(2):
        inl = []
        for a, b in segs:
            nrm = math.hypot(1.0, a)
            d = abs(vp[0] - a * vp[1] - b) / nrm
            if d < 18.0:
                inl.append((a, b))
        if len(inl) < 2:
            break
        A = []
        rhs = []
        for a, b in inl:
            nrm = math.hypot(1.0, a)
            A.append([1.0 / nrm, -a / nrm])
            rhs.append(b / nrm)
        try:
            sol, *_ = np.linalg.lstsq(np.asarray(A), np.asarray(rhs), rcond=None)
        except Exception:
            break
        if np.all(np.isfinite(sol)):
            vp = sol
    return float(vp[0]), float(vp[1])


def _vp_from_drivable(da_mask: np.ndarray, W: int, H: int):
    """没有车道线时的退路：拟合可行驶区左右边界的交点作为消失点。"""
    m = da_mask > 127
    rows = []
    for y in range(int(0.45 * H), int(0.96 * H), 4):
        xs = np.nonzero(m[y])[0]
        if len(xs) < 20:
            continue
        rows.append((y, float(xs.min()), float(xs.max())))
    if len(rows) < 5:
        return None
    ys = np.array([r[0] for r in rows], float)
    left = np.array([r[1] for r in rows], float)
    right = np.array([r[2] for r in rows], float)

    def fit(ys_, xs_):
        A = np.column_stack([ys_, np.ones_like(ys_)])
        sol, *_ = np.linalg.lstsq(A, xs_, rcond=None)
        return float(sol[0]), float(sol[1])

    try:
        a1, b1 = fit(ys, left)
        a2, b2 = fit(ys, right)
    except Exception:
        return None
    if abs(a1 - a2) < 0.08:
        return None
    y = (b2 - b1) / (a1 - a2)
    x = a1 * y + b1
    if not (-0.6 * H <= y <= 0.88 * H):
        return None
    return float(x), float(y)


def estimate_ground_calib(lane_mask: np.ndarray, da_mask: np.ndarray | None = None):
    """从车道线/可行驶区掩码估计消失点、车道斜率与相机高度。"""
    H, W = lane_mask.shape[:2]
    mask = (lane_mask > 127).astype(np.uint8)
    vp = None
    if mask.sum() > 80:
        try:
            lines = cv2.HoughLinesP(mask * 255, 1, np.pi / 180, threshold=25,
                                    minLineLength=25, maxLineGap=8)
        except Exception:
            lines = None
        segs = []
        if lines is not None:
            for l in np.asarray(lines).reshape(-1, 4):
                x1, y1, x2, y2 = map(float, l)
                dy = y2 - y1
                if abs(dy) < 18:
                    continue
                a = (x2 - x1) / dy
                if abs(a) > 3.0:
                    continue
                segs.append((a, x1 - a * y1))
        if len(segs) >= 2:
            vp = _vp_from_segments(segs, W, H)
    if vp is None and da_mask is not None and (da_mask > 127).sum() > 500:
        vp = _vp_from_drivable(da_mask, W, H)
    if vp is None:
        return None
    u_h, v_h = vp
    if not (0.05 * W < u_h < 0.95 * W and -0.15 * H < v_h < 0.75 * H):
        return None

    # 过消失点的每条直线满足斜率 s=(u-u_h)/(v-v_h) 恒定；聚类得到各条车道线
    slopes = []
    if mask.sum() > 80:
        ys, xs = np.nonzero(mask)
        dv = ys - v_h
        ok = (dv > 0.06 * H) & (ys > 0.35 * H)
        xs, dv = xs[ok], dv[ok]
        if len(xs) > 50:
            s = (xs - u_h) / dv
            s = s[np.abs(s) < 2.2]
            if len(s) > 30:
                hist, edges = np.histogram(s, bins=132, range=(-2.2, 2.2))
                sm = np.convolve(hist, np.ones(5) / 5, mode="same")
                thr = max(12, int(0.08 * sm.max())) if sm.max() > 0 else 12
                peaks = []
                for i in range(1, len(sm) - 1):
                    if sm[i] >= thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]:
                        c = 0.5 * (edges[i] + edges[i + 1])
                        near = s[(s > c - 0.09) & (s < c + 0.09)]
                        peaks.append([float(near.mean()) if len(near) else float(c), int(sm[i])])
                peaks.sort(key=lambda p: p[0])
                merged = []
                for s0, w in peaks:
                    if merged and s0 - merged[-1][0] < 0.12:
                        if w > merged[-1][1]:
                            merged[-1] = [s0, w]
                    else:
                        merged.append([s0, w])
                if merged:
                    wmax = max(p[1] for p in merged)
                    slopes = [round(float(p[0]), 4) for p in merged if p[1] >= 0.3 * wmax]

    # 车道斜率间距 Δs = 车道宽 / 相机高度 → 反推相机高度
    cam_h = None
    if len(slopes) >= 2:
        ss = sorted(slopes)
        gaps = [ss[i + 1] - ss[i] for i in range(len(ss) - 1)]
        gaps = [g for g in gaps if g > 0.06]
        if gaps:
            prior_ds = LANE_WIDTH_M / DEFAULT_CAM_H
            ests = []
            for g in gaps:
                k = max(1, int(round(g / prior_ds)))
                if 0.45 * prior_ds * k < g < 1.8 * prior_ds * k:
                    ests.append(LANE_WIDTH_M * k / g)
            if ests:
                cam_h = float(np.median(ests))
    if cam_h is None:
        cam_h = DEFAULT_CAM_H
    cam_h = max(2.2, min(16.0, cam_h))
    f = FOCAL_RATIO * W
    return {
        "width": W,
        "height": H,
        "f": round(f, 2),
        "cam_h": round(cam_h, 3),
        "vp": [round(float(u_h), 2), round(float(v_h), 2)],
        "slopes": slopes[:10],
        "lanes": len(slopes),
        "lane_w": LANE_WIDTH_M,
    }


# ---------------------------------------------------------------------------
# 模型封装与后台服务
# ---------------------------------------------------------------------------
class LaneSegmenter:
    def __init__(self):
        self._sess = None
        self._in = ""
        self._rk = None

    def available(self) -> bool:
        return model_ready()

    def _load(self):
        if self._sess is not None or self._rk is not None:
            return
        rk_path = _rknn_path()
        if rk_path is not None:
            from .rknn_backend import RknnRunner
            try:
                self._rk = RknnRunner(rk_path, core_env="CCTV_RKNN_LANE_CORES")
                log.info("车道/可行驶区模型已加载: %s (RKNN NPU)", rk_path.name)
                return
            except Exception as exc:
                log.warning("车道模型 RKNN 加载失败，回退 ONNX: %s", exc)
                self._rk = None
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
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
                log.warning("车道模型 GPU 推理不可用，回退 CPU: %s", exc)
                self._sess = ort.InferenceSession(str(MODEL_PATH), so,
                                                  providers=["CPUExecutionProvider"])
            else:
                raise
        self._in = self._sess.get_inputs()[0].name
        log.info("车道/可行驶区模型已加载: %s (%s)", MODEL_PATH.name,
                 self._sess.get_providers()[0])

    @staticmethod
    def _nhwc(arr):
        """把 RKNN 输出统一成 HWC：兼容 [1,2,H,W] / [1,H,W,2] / [H,W,2]。"""
        a = np.asarray(arr)
        if a.ndim == 4:
            a = a[0]
        if a.ndim == 3 and a.shape[0] == 2 and a.shape[-1] != 2:
            a = np.transpose(a, (1, 2, 0))
        return a

    def infer(self, frame_bgr):
        """返回 (可行驶区掩码, 车道线掩码) 均为 360×640 uint8（255=是）。"""
        self._load()
        if self._rk is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            x = np.ascontiguousarray(rgb[None])  # NHWC uint8，/255 已在转换时写入
            outs = self._rk.infer(x)
            da = self._nhwc(outs[0])
            ll = self._nhwc(outs[1])
            da_mask = (da[..., 1] > da[..., 0]).astype(np.uint8) * 255
            ll_mask = (ll[..., 1] > ll[..., 0]).astype(np.uint8) * 255
            return da_mask, ll_mask
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None])
        da, ll = self._sess.run(None, {self._in: x})[:2]
        da_mask = (da[0, 1] > da[0, 0]).astype(np.uint8) * 255
        ll_mask = (ll[0, 1] > ll[0, 0]).astype(np.uint8) * 255
        return da_mask, ll_mask


class LaneService:
    def __init__(self):
        self._cond = threading.Condition()
        self._slot = None
        self._thread: threading.Thread | None = None
        self._last_submit = 0.0
        self._calib = None
        self._valid = 0
        self._locked = False
        self._t0 = 0.0
        self._ll_mem = None
        self._da_mem = None

    def reset(self):
        self._calib = None
        self._valid = 0
        self._locked = False
        self._ll_mem = None
        self._da_mem = None
        with self._cond:
            self._slot = None

    def ready(self) -> bool:
        """是否可以接受新帧（解码线程据此决定是否做缩放，避免白做功）。"""
        return model_ready() and time.time() - self._last_submit >= MIN_INTERVAL

    def submit(self, frame, ts: float) -> None:
        if frame is None or not model_ready():
            return
        now = time.time()
        if now - self._last_submit < MIN_INTERVAL:
            return
        self._last_submit = now
        try:
            small = cv2.resize(frame, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        except Exception:
            return
        with self._cond:
            self._slot = (small, float(ts))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True,
                                                name="lane3d")
                self._thread.start()
            self._cond.notify()

    def _update_calib(self, raw: dict) -> dict:
        """多帧平滑，固定机位稳定后锁定消失点与相机高度。"""
        # 当前帧检出足够的车道线时以当前帧为准（镜头在动，旧画面车道线不能残留，
        # 否则 3D 重建会滞后数秒）；只有本帧几乎没检到时才用短时记忆兜底
        old = self._calib
        if len(raw.get("slopes") or []) < 2 and old and len(old.get("slopes") or []) >= 2:
            raw["slopes"] = old["slopes"]
            raw["lanes"] = old.get("lanes", len(raw["slopes"]))
            raw["cam_h"] = old.get("cam_h", raw.get("cam_h", DEFAULT_CAM_H))
        has_scale = len(raw.get("slopes") or []) >= 2
        if self._calib is None:
            self._calib = dict(raw)
            self._valid = 1 if has_scale else 0
            self._t0 = time.time()
        elif not self._locked:
            c = self._calib
            a = 0.3
            c["vp"][0] += (raw["vp"][0] - c["vp"][0]) * a
            c["vp"][1] += (raw["vp"][1] - c["vp"][1]) * a
            if has_scale:
                c["cam_h"] += (raw["cam_h"] - c["cam_h"]) * a
                self._valid += 1
            c["slopes"] = raw.get("slopes") or c.get("slopes") or []
            c["lanes"] = raw.get("lanes", len(c["slopes"]))
            if self._valid >= 6 and time.time() - self._t0 >= 2.5:
                self._locked = True
        else:
            # 锁定后仍缓慢跟随消失点与相机高度（画面在动时俯仰/坡度会漂），
            # 小步长平滑：跟得上画面变化，又不会被单帧噪声带抖
            c = self._calib
            c["vp"][0] += (raw["vp"][0] - c["vp"][0]) * 0.25
            c["vp"][1] += (raw["vp"][1] - c["vp"][1]) * 0.25
            if has_scale:
                c["cam_h"] += (raw["cam_h"] - c["cam_h"]) * 0.08
            c["slopes"] = raw.get("slopes") or c.get("slopes") or []
            c["lanes"] = raw.get("lanes", len(c["slopes"]))
        out = dict(self._calib)
        out["locked"] = self._locked
        return out

    def _loop(self):
        from .state import state
        seg = LaneSegmenter()
        try:
            seg._load()
        except Exception as exc:
            log.warning("车道模型加载失败: %s", exc)
            return
        while True:
            with self._cond:
                while self._slot is None:
                    self._cond.wait()
                small, ts = self._slot
                self._slot = None
            try:
                da, ll = seg.infer(small)
            except Exception as exc:
                log.warning("车道/可行驶区推理失败: %s", exc)
                continue
            # 掩码记忆：以当前帧为主，只有本帧几乎没检到目标时才用短时衰减记忆兜底
            # （半衰期约 0.3s），避免镜头移动时旧画面车道线残留导致重建滞后
            ll_f = ll.astype(np.float32)
            da_f = da.astype(np.float32)
            if self._ll_mem is None:
                self._ll_mem = ll_f
                self._da_mem = da_f
            else:
                if int((ll > 127).sum()) >= 400:
                    self._ll_mem = ll_f
                else:
                    self._ll_mem = np.maximum(self._ll_mem * 0.5, ll_f)
                if int((da > 127).sum()) >= 3000:
                    self._da_mem = da_f
                else:
                    self._da_mem = np.maximum(self._da_mem * 0.5, da_f)
            ll_use = np.where(self._ll_mem > 90, 255, 0).astype(np.uint8)
            da_use = np.where(self._da_mem > 110, 255, 0).astype(np.uint8)

            # 车道线先膨胀再缩小，避免细线在降采样时断掉
            ll_d = cv2.dilate(ll_use, np.ones((3, 3), np.uint8))
            ll_small = cv2.resize(ll_d, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            ll_small = np.where(ll_small > 24, 255, 0).astype(np.uint8)
            da_small = cv2.resize(da_use, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            da_small = np.where(da_small > 100, 255, 0).astype(np.uint8)
            try:
                raw = estimate_ground_calib(ll_use, da_use)
            except Exception:
                log.debug("自动标定估计失败", exc_info=True)
                raw = None
            calib = self._update_calib(raw) if raw is not None else (
                dict(self._calib, locked=self._locked) if self._calib else None)
            state.set_roadseg(da_small.tobytes(), ll_small.tobytes(),
                              OUT_W, OUT_H, ts, calib)


service = LaneService()
