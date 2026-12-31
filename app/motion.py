# -*- coding: utf-8 -*-
"""相机运动补偿（CMC）与检测间隙光流补帧。

在检测热路径之外低频采样降采样灰度帧：
- 用相位相关估计相邻采样帧的全局平移，换算成显示像素速度，供跟踪器在外推时
  补偿相机运动变化（CMC）；
- 缓存最近一段时间的历史灰度帧，检测断档时对目标框做稀疏光流，得到比匀速
  外推更贴合车辆实际位移的预测（光流补帧）。

采样频率约 15Hz（MOTION_SAMPLE_INTERVAL），只做 320x180 灰度运算，开销很小。
目标时刻之后没有采样帧时，用最近一对已完成采样帧的速度外推补上（past-pair），
保证 30~100ms 外推窗口都能用上光流结果。
"""
from __future__ import annotations

import bisect
import os
import threading
from collections import deque

import cv2
import numpy as np

MOTION_ENABLED = os.environ.get("CCTV_MOTION", "1").strip().lower() not in ("0", "false", "off")
CMC_ENABLED = os.environ.get("CCTV_CMC", "1").strip().lower() not in ("0", "false", "off")
FLOW_ENABLED = os.environ.get("CCTV_FLOW", "1").strip().lower() not in ("0", "false", "off")
SAMPLE_W, SAMPLE_H = 320, 180     # 光流采样分辨率：480x270 实测会把检测帧率拖低 ~10%，
                                  # 保持 320x180 控制整帧拷贝与 LK 开销
MOTION_SAMPLE_INTERVAL = 0.065    # 采样间隔（秒），约 15Hz（30Hz 会增加整帧拷贝/
                                  # 光流开销，实测把检测帧率从 ~59 拖到 ~53，撤回）
FRAME_BUFFER = 48                 # 历史帧缓存（15Hz 约 3.2 秒）
CMC_MIN_INTERVAL = 0.06           # 相机运动估计仍约 15Hz 做一次相位相关，控制 CPU
CMC_EMA = 0.35                    # 相机速度平滑系数
CMC_MAX_SPEED = 3500.0            # 相机速度上限（1080p 基准像素/秒）
CMC_MIN_RESP = 0.08               # 相位相关响应度下限，太低说明画面整体变化不可信
FLOW_MIN_DT = 0.025               # 光流两端帧最小间隔（秒）
FLOW_MIN_GAP = 0.03               # 检测年龄超过该值就用光流补帧（覆盖 30ms 以上外推窗口）
FLOW_MAX_GAP = 0.35               # 检测年龄超过该值不再用光流（长时间丢失按失活处理）
FLOW_MAX_DISP_RATIO = 1.2       # 光流位移超过框尺寸该比例视为跟丢
FLOW_BLEND = 0.4                # 光流修正与卡尔曼外推的融合系数（1=完全采用光流）
FLOW_MAX_CORR_RATIO = 0.06      # 光流对卡尔曼外推的最大修正幅度（相对框尺寸）
FLOW_TRUST_RATIO = 0.25         # 光流与卡尔曼差异超过该比例视为不可靠，弃用本次光流
# 光流速度缓存条数上限：每个采样版本内每条约 200B，2048 条约 0.4MB。
# 密集车流 100+ 轨迹 × 多个外推时刻会超过旧上限 128 导致整表清空抖动，
# 板端内存余量充足，直接给足缓存避免重复做 LK。
FLOW_CACHE_MAX = 2048
# 光流速度缓存时间桶（秒）：采样帧 15Hz 更新，但车辆速度在 ~0.12s 内变化很小；
# 同一桶内复用上次 LK 结果，避免每对采样帧都同步跑一次 LK（每次 1~2ms 会周期性
# 出现在检测线程的「跟踪更新」里）。
FLOW_KEY_BUCKET = 0.12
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
        # 无锁快照 (frames_tuple, ts_list)：每采一帧采样才更新一次，检测/推流线程
        # 查光流时直接复用，省掉每条轨迹加锁 list(self.frames) 拷贝与 O(n) 选帧扫描
        self._snap = None
        # 异步光流：检测线程只登记目标并唤醒运动线程算 LK，避免 cv2 LK（1~2ms/次）
        # 周期性卡在检测线程的「跟踪更新 / 坐标推送」里
        self._flow_wake = threading.Event()
        self._pending = None  # (items, ts1)
        self.async_mode = False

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
            self._snap = None
            prev = self._prev_gray
            prev_ts = self._prev_ts
            do_cmc = prev is not None and (ts - prev_ts) >= CMC_MIN_INTERVAL
            if prev is None or do_cmc:
                self._prev_gray = gray
                self._prev_ts = ts
        if prev is None or not do_cmc:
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
    def _flow_key(x, y, w, h, ta: float, tb: float, tid=None):
        """缓存键：同一目标在同一对采样帧上的光流只算一次（避免每帧检测都重建金字塔）。

        有 track id 时用它做键（框在采样窗口内轻微移动仍复用同一结果）；没有 id 时
        退回量化框坐标。ta/tb 是实际参与光流的两帧时间戳。
        """
        if tid is not None:
            return ("t", int(tid), int(tb / FLOW_KEY_BUCKET))
        return (round(x / 4), round(y / 4), round(w / 4), round(h / 4),
                round(ta, 3), round(tb, 3))

    def _frames_snapshot(self):
        """返回 (frames_tuple, ts_list) 只读快照：每次采样只重建一次，读取无需加锁。"""
        snap = self._snap
        if snap is None:
            with self.lock:
                frames = tuple(self.frames)
            snap = (frames, [f[0] for f in frames])
            self._snap = snap
        return snap

    @staticmethod
    def _pick_pair(frames, ts_list, ts0: float, ts1: float):
        """选光流起止帧下标：起点取最接近 ts0 的采样帧，终点取不晚于 ts1+20ms 的帧；
        若 ts0 之后还没采到帧，则退用最近一对已完成采样帧（past-pair）估速度。
        用二分查找代替 O(n) 扫描（此前密集车流时每条轨迹每次外推都扫一遍 48 帧）。"""
        n = len(ts_list)
        if n < 2:
            return None
        a_idx = bisect.bisect_left(ts_list, ts0)
        if a_idx >= n:
            a_idx = n - 1
        elif a_idx > 0 and abs(ts_list[a_idx - 1] - ts0) <= abs(ts_list[a_idx] - ts0):
            a_idx -= 1
        b_idx = bisect.bisect_right(ts_list, ts1 + 0.02) - 1
        if b_idx <= a_idx:
            if a_idx < 1:
                return None
            a_idx, b_idx = a_idx - 1, a_idx
        if ts_list[b_idx] - ts_list[a_idx] < FLOW_MIN_DT:
            return None
        return a_idx, b_idx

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
        """为一组 (bbox, ts0[, tid]) 批量算光流速度并写入缓存。

        逐目标调用 calcOpticalFlowPyrLK 每次都会重建两张图的金字塔；密集车流下
        几十个目标一起外推时这是检测/推流线程的主要 Python 开销。这里按起止采样帧
        分组，把同组所有目标的 4x3 网格点拼成一次 LK 调用（内存缓存结果），
        后续 local_shift 直接命中，结果与逐目标计算一致。
        """
        if not items:
            return
        frames, ts_list = self._frames_snapshot()
        cache = self._flow_cache
        if len(frames) < 2:
            return
        sx = SAMPLE_W / max(self.src_w, 1.0)
        sy = SAMPLE_H / max(self.src_h, 1.0)
        pending = []  # (ckey, w, h, dt_f, pts)
        groups = {}
        for item in items:
            try:
                bbox, ts0 = item[0], item[1]
                tid = item[2] if len(item) > 2 else None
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
            # 选定“到目标时刻为止最近的一对已完成采样帧”统一算速度：不同轨迹的
            # detect_ts 各不相同，若按 ts0 选帧会把一批目标拆成好几个帧对，每对都要
            # 单独跑一次 LK（实测比统一帧对多 5~6 倍调用）；统一帧对后所有目标点一次算完
            pair = self._pick_pair(frames, ts_list, ts1, ts1)
            if pair is None:
                continue
            a_idx, b_idx = pair
            ta = frames[a_idx][0]
            tb = frames[b_idx][0]
            dt_f = tb - ta
            ckey = self._flow_key(x, y, w, h, ta, tb, tid)
            if ckey in cache:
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
                # 320x180 下 65ms 典型位移仅几像素，win=15/maxLevel=2 与旧参数
                # (21/3) 实测中位差异 <0.5px@4K，单次耗时降约 4 成
                nxt, st, _err = cv2.calcOpticalFlowPyrLK(
                    ga, gb, all_pts, None, winSize=(15, 15), maxLevel=2,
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
                # 每组只有 4~12 个点：np.median 在这么小的数组上调度开销比计算还大
                # （密集车流时每次批量几十组，实测占 prefetch 近 4 成时间），手写排序中位数
                xs = disp[:, 0].tolist()
                ys = disp[:, 1].tolist()
                xs.sort()
                ys.sort()
                n_g = len(xs)
                ldx = 0.5 * (xs[(n_g - 1) // 2] + xs[n_g // 2])
                ldy = 0.5 * (ys[(n_g - 1) // 2] + ys[n_g // 2])
                dt_f = pending[idx][3]
                results[idx] = ((ldx / sx) / dt_f, (ldy / sy) / dt_f)
        with self.lock:
            if len(self._flow_cache) > FLOW_CACHE_MAX:
                self._flow_cache.clear()
            for idx, rec in enumerate(pending):
                self._flow_cache[rec[0]] = results.get(idx)

    def queue_prefetch(self, items, ts1: float) -> None:
        """异步模式：登记一批待算光流的目标，由运动线程空闲时执行 LK。"""
        if not items:
            return
        with self.lock:
            self._pending = (list(items), float(ts1))
        self.async_mode = True
        self._flow_wake.set()

    def service_pending(self) -> None:
        """在运动线程中消费 queue_prefetch 登记的任务（检测线程不再同步跑 LK）。"""
        with self.lock:
            job = self._pending
            self._pending = None
        if job is None:
            return
        items, ts1 = job
        try:
            self.prefetch(items, ts1)
        except Exception:
            pass

    def local_shift(self, bbox, ts0: float, ts1: float, tid=None):
        """用稀疏光流估计目标框从 ts0 到 ts1 的位移（显示像素）。

        返回 (dx, dy) 或 None（历史帧不足/光流不可靠）。
        """
        if ts1 - ts0 < FLOW_MIN_GAP:
            return None
        x, y, w, h = (float(v) for v in bbox)
        if w <= 1 or h <= 1:
            return None
        frames, ts_list = self._frames_snapshot()
        cache = self._flow_cache
        if len(frames) < 2:
            return None
        # 检测时刻早于缓存窗口（长时间丢失目标）不做光流
        if ts0 < frames[0][0] - 0.12:
            return None
        pair = self._pick_pair(frames, ts_list, ts1, ts1)
        if pair is None:
            return None
        a_idx, b_idx = pair
        ta = frames[a_idx][0]
        tb = frames[b_idx][0]
        # 同一目标在同一对采样帧只算一次光流，按速度外推到请求时刻
        ckey = self._flow_key(x, y, w, h, ta, tb, tid)
        if ckey in cache:
            return self._shift_from_vel(cache[ckey], w, h, ts0, ts1)
        if self.async_mode:
            # 异步模式下缺缓存直接退回卡尔曼预测，不再在检测线程同步补算 LK；
            # 运动线程会在本轮/下一轮采样后补齐缓存
            return None
        self.prefetch([(bbox, ts0, tid)], ts1)
        frames2, ts_list2 = self._frames_snapshot()
        cache2 = self._flow_cache
        pair2 = self._pick_pair(frames2, ts_list2, ts1, ts1)
        if pair2 is None:
            return None
        a2, b2 = pair2
        key2 = self._flow_key(x, y, w, h, frames2[a2][0], frames2[b2][0], tid)
        return self._shift_from_vel(cache2.get(key2), w, h, ts0, ts1)
