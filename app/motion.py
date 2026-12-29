# -*- coding: utf-8 -*-
"""相机运动补偿（CMC）与检测间隙光流补帧。

在检测热路径之外低频采样降采样灰度帧：
- 用相位相关估计相邻采样帧的全局平移，换算成显示像素速度，供跟踪器在外推时
  补偿相机运动变化（CMC）；
- 缓存最近一段时间的历史灰度帧，检测断档时对目标框做稀疏光流，得到比匀速
  外推更贴合车辆实际位移的预测（光流补帧）。

采样频率约 15Hz（MOTION_SAMPLE_INTERVAL），只做 320x180 灰度运算，开销很小。
"""
from __future__ import annotations

import os
import threading
from collections import deque

import cv2
import numpy as np

MOTION_ENABLED = os.environ.get("CCTV_MOTION", "1").strip().lower() not in ("0", "false", "off")
CMC_ENABLED = os.environ.get("CCTV_CMC", "1").strip().lower() not in ("0", "false", "off")
FLOW_ENABLED = os.environ.get("CCTV_FLOW", "1").strip().lower() not in ("0", "false", "off")
SAMPLE_W, SAMPLE_H = 320, 180
MOTION_SAMPLE_INTERVAL = 0.065  # 采样间隔（秒），约 15Hz
FRAME_BUFFER = 24               # 历史帧缓存，约 1.5 秒
CMC_EMA = 0.35                  # 相机速度平滑系数
CMC_MAX_SPEED = 3500.0          # 相机速度上限（1080p 基准像素/秒）
CMC_MIN_RESP = 0.08             # 相位相关响应度下限，太低说明画面整体变化不可信
FLOW_MIN_DT = 0.025             # 光流两端帧最小间隔（秒）
FLOW_MIN_GAP = 0.05             # 检测年龄超过该值才用光流补帧（正常 60fps 检测不触发）
FLOW_MAX_GAP = 0.35             # 检测年龄超过该值不再用光流（长时间丢失按失活处理）
FLOW_MAX_DISP_RATIO = 1.2       # 光流位移超过框尺寸该比例视为跟丢
FLOW_BLEND = 0.4                # 光流修正与卡尔曼外推的融合系数（1=完全采用光流）
FLOW_MAX_CORR_RATIO = 0.06      # 光流对卡尔曼外推的最大修正幅度（相对框尺寸）
FLOW_TRUST_RATIO = 0.25         # 光流与卡尔曼差异超过该比例视为不可靠，弃用本次光流
# 光流速度缓存条数上限：每个采样版本内每条约 200B，2048 条约 0.4MB。
# 密集车流 100+ 轨迹 × 多个外推时刻会超过旧上限 128 导致整表清空抖动，
# 板端内存余量充足，直接给足缓存避免重复做 LK。
FLOW_CACHE_MAX = 2048
CMC_DEADBAND = 120.0            # 相机速度变化死区（1080p px/s），低于此视为噪声
CMC_GAIN = 0.5                  # 相机速度差修正增益（抑制相机速度估计噪声）
CMC_MAX_CORR_RATIO = 0.12       # 相机运动补偿最大修正幅度（相对框尺寸）


class MotionTracker:
    """低频画面运动估计：全局相机运动速度 + 局部目标光流位移。"""

    def __init__(self, src_w: int, src_h: int):
        self.src_w = float(src_w or 1920)
        self.src_h = float(src_h or 1080)
        self.lock = threading.Lock()
        self.frames: deque = deque(maxlen=FRAME_BUFFER)  # (ts, gray uint8)
        self.cam_vel = [0.0, 0.0]
        self._prev_gray = None
        self._prev_ts = 0.0
        self._last_push_ts = 0.0
        self._n_estimates = 0
        self._win = cv2.createHanningWindow((SAMPLE_W, SAMPLE_H), cv2.CV_32F)
        self._version = 0
        self._flow_cache: dict = {}

    def push_frame(self, ts: float, gray: np.ndarray) -> None:
        """喂入一张降采样灰度帧（SAMPLE_W x SAMPLE_H），更新相机速度与历史缓存。"""
        if gray is None or gray.size == 0 or ts <= 0:
            return
        if gray.shape[1] != SAMPLE_W or gray.shape[0] != SAMPLE_H:
            gray = cv2.resize(gray, (SAMPLE_W, SAMPLE_H), interpolation=cv2.INTER_AREA)
        if gray.dtype != np.uint8:
            gray = gray.astype(np.uint8)
        with self.lock:
            # 时间戳重复/倒退的帧不参与运动估计
            if ts <= self._last_push_ts:
                return
            self._last_push_ts = ts
            self.frames.append((ts, gray))
            self._version += 1
            prev = self._prev_gray
            prev_ts = self._prev_ts
            self._prev_gray = gray
            self._prev_ts = ts
        if prev is None:
            return
        dt = ts - prev_ts
        if dt < FLOW_MIN_DT or dt > 0.5:
            return
        try:
            (dx, dy), resp = cv2.phaseCorrelate(
                prev.astype(np.float32), gray.astype(np.float32), self._win)
        except Exception:
            return
        if not (np.isfinite(dx) and np.isfinite(dy)) or resp < CMC_MIN_RESP:
            return
        sx = self.src_w / SAMPLE_W
        sy = self.src_h / SAMPLE_H
        vx = dx * sx / dt
        vy = dy * sy / dt
        lim = CMC_MAX_SPEED * max(self.src_w / 1920.0, 1.0)
        vx = max(-lim, min(lim, vx))
        vy = max(-lim, min(lim, vy))
        with self.lock:
            if self._n_estimates == 0:
                self.cam_vel = [vx, vy]
            else:
                a = CMC_EMA
                self.cam_vel[0] += a * (vx - self.cam_vel[0])
                self.cam_vel[1] += a * (vy - self.cam_vel[1])
            self._n_estimates += 1

    def get_cam_vel(self) -> list[float]:
        with self.lock:
            return [self.cam_vel[0], self.cam_vel[1]]

    @staticmethod
    def _flow_key(x, y, w, h, ts0: float, version: int):
        return (round(x / 4), round(y / 4), round(w / 4), round(h / 4),
                round(ts0, 3), version)

    @staticmethod
    def _shift_from_vel(cached, w, h, ts0, ts1):
        if cached is None:
            return None
        vx, vy = cached
        dx, dy = vx * (ts1 - ts0), vy * (ts1 - ts0)
        if abs(dx) > max(w * FLOW_MAX_DISP_RATIO, 40.0) \
                or abs(dy) > max(h * FLOW_MAX_DISP_RATIO, 40.0):
            return None
        return dx, dy

    def prefetch(self, items, ts1: float) -> None:
        """为一组 (bbox, ts0) 批量算光流速度并写入缓存。

        逐目标调用 calcOpticalFlowPyrLK 每次都会重建两张图的金字塔；密集车流下
        几十个目标一起外推时这是检测/推流线程的主要 Python 开销。这里按起止采样帧
        分组，把同组所有目标的 4x3 网格点拼成一次 LK 调用（内存缓存结果），
        后续 local_shift 直接命中，结果与逐目标计算一致。
        """
        if not items:
            return
        with self.lock:
            frames = list(self.frames)
            version = self._version
            cache = self._flow_cache
        if len(frames) < 2:
            return
        sx = SAMPLE_W / max(self.src_w, 1.0)
        sy = SAMPLE_H / max(self.src_h, 1.0)
        pending = []  # (ckey, w, h, dt_f, pts)
        groups = {}
        for bbox, ts0 in items:
            try:
                x, y, w, h = (float(v) for v in bbox)
            except Exception:
                continue
            if w <= 1 or h <= 1:
                continue
            gap = ts1 - ts0
            if gap < FLOW_MIN_GAP or gap > FLOW_MAX_GAP:
                continue
            # 检测时刻早于缓存窗口（长时间丢失目标）不做光流
            if ts0 < frames[0][0] - 0.12:
                continue
            ckey = self._flow_key(x, y, w, h, ts0, version)
            if ckey in cache:
                continue
            # 起点帧取最接近检测时刻 ts0 的采样帧，终点帧取最接近 ts1 且不早于起点的帧
            a_idx = min(range(len(frames)), key=lambda i: abs(frames[i][0] - ts0))
            b_idx = a_idx
            for i in range(len(frames) - 1, a_idx, -1):
                if frames[i][0] <= ts1 + 0.02:
                    b_idx = i
                    break
            if b_idx <= a_idx:
                continue
            ta = frames[a_idx][0]
            tb = frames[b_idx][0]
            dt_f = tb - ta
            if dt_f < FLOW_MIN_DT:
                continue
            # 在目标框内部取 4x3 网格点，避开边缘背景
            px0, py0, px1, py1 = x * sx, y * sy, (x + w) * sx, (y + h) * sy
            gx = [px0 + (px1 - px0) * f for f in (0.2, 0.4, 0.6, 0.8)]
            gy = [py0 + (py1 - py0) * f for f in (0.25, 0.5, 0.75)]
            pts = np.array([[cx, cy] for cy in gy for cx in gx],
                           dtype=np.float32).reshape(-1, 1, 2)
            pts[:, 0, 0] = np.clip(pts[:, 0, 0], 1, SAMPLE_W - 2)
            pts[:, 0, 1] = np.clip(pts[:, 0, 1], 1, SAMPLE_H - 2)
            idx = len(pending)
            pending.append((ckey, w, h, dt_f, pts))
            groups.setdefault((a_idx, b_idx), []).append((idx, pts))
        if not pending:
            return
        results = {}
        npts = 12
        for (a_idx, b_idx), grp in groups.items():
            ga = frames[a_idx][1]
            gb = frames[b_idx][1]
            all_pts = np.concatenate([p for _, p in grp], axis=0)
            try:
                nxt, st, _err = cv2.calcOpticalFlowPyrLK(
                    ga, gb, all_pts, None, winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
            except Exception:
                continue
            if nxt is None or st is None:
                continue
            for k, (idx, _p) in enumerate(grp):
                sl = slice(k * npts, (k + 1) * npts)
                good = st[sl].reshape(-1) == 1
                if int(good.sum()) < 4:
                    results[idx] = None
                    continue
                disp = (nxt[sl] - all_pts[sl]).reshape(-1, 2)[good]
                ldx = float(np.median(disp[:, 0]))
                ldy = float(np.median(disp[:, 1]))
                dt_f = pending[idx][3]
                results[idx] = ((ldx / sx) / dt_f, (ldy / sy) / dt_f)
        with self.lock:
            if len(self._flow_cache) > FLOW_CACHE_MAX:
                self._flow_cache.clear()
            for idx, rec in enumerate(pending):
                self._flow_cache[rec[0]] = results.get(idx)

    def local_shift(self, bbox, ts0: float, ts1: float):
        """用稀疏光流估计目标框从 ts0 到 ts1 的位移（显示像素）。

        返回 (dx, dy) 或 None（历史帧不足/光流不可靠）。
        """
        if ts1 - ts0 < FLOW_MIN_GAP:
            return None
        x, y, w, h = (float(v) for v in bbox)
        if w <= 1 or h <= 1:
            return None
        with self.lock:
            frames = list(self.frames)
            version = self._version
            cache = self._flow_cache
        if len(frames) < 2:
            return None
        # 检测时刻早于缓存窗口（长时间丢失目标）不做光流
        if ts0 < frames[0][0] - 0.12:
            return None
        # 同一目标框在同一采样版本只算一次光流，按速度外推到请求时刻；
        # 缓存足够大，容纳一个版本内全部轨迹（密集车流 100+ 条也不抖动清空）
        ckey = self._flow_key(x, y, w, h, ts0, version)
        if ckey in cache:
            return self._shift_from_vel(cache[ckey], w, h, ts0, ts1)
        self.prefetch([(bbox, ts0)], ts1)
        with self.lock:
            version2 = self._version
            cache = self._flow_cache
            ckey2 = self._flow_key(x, y, w, h, ts0, version2)
            cached = cache.get(ckey2) if ckey2 in cache else cache.get(ckey)
        return self._shift_from_vel(cached, w, h, ts0, ts1)
