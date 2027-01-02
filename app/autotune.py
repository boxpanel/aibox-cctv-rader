# -*- coding: utf-8 -*-
"""自动校准：在线监测「框是否贴合物体 / 是否滞后 / 是否抖动」，并小步自优化参数。

监测指标（最近评估窗口内聚合，均由真实运行数据得到）：
- lag_ms        检测框相对运动目标的滞后（卡尔曼新息沿运动方向投影 / 速度）
- jitter_px     检测框中心相对匀速外推的高频残差（1080p 像素）
- edge_px       框四边与图像梯度峰的偏差（抽样检测帧测量，1080p 像素）
- fit_ms        外推后框相对图像真实边缘的沿运动时间误差（|dx·v|/|v|²，取窗口中位，
                 1080p）：把轨迹框按快照帧时刻外推（Tracker.at）后与该帧图像比对，
                 直接反映浏览器上看到的框（含卡尔曼外推/光流/插值）贴不贴车
- ghost_ratio   推送目标中外推过久（age 超过阈值）的比例（幽灵框风险）
- push_lag_ms   外推上限截断导致推送坐标落后主码流的毫秒数
- flicker_pct   已确认车辆因漏检被隐藏的比例（每 100 次车辆检测更新发生几次）
- disp_jitter_px / disp_lag_ms  浏览器显示层上报的框抖动与显示滞后

优化方法：坐标下降小步爬山 + 前后对称 A/B 对比。
一个参数的候选值先试「候选窗口」，再回到原值采「回滚窗口」，与候选前的基线窗口
一起比较：候选代价 < 两个原值窗口的平均代价（明显改善）则保留，否则回滚并反向再试。
前后对称采样抵消车流密度/场景漂移，避免把「车变多了」误判成参数变差。
所有参数都有安全上下限，每次改动记入历史；收敛后进入锁定监测，代价持续恶化时自动解锁重跑。
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

log = logging.getLogger(__name__)

# 可调参数：默认值 / 安全上下限 / 单步幅度（绝对量，按各自量纲）
# 影响方向（供维护参考）：
#   kf_q_pos  ↑ 跟得更紧（滞后↓、抖动↑）      ↓ 更稳（滞后↑、抖动↓）
#   kf_r_pos  ↑ 更信预测（抖动↓、滞后↑）      ↓ 更信观测（滞后↓、抖动↑）
#   push_extrap_sec ↑ 检测断档时框跟得更久（push 滞后↓、幽灵风险↑）
#   lost_hide_sec   ↑ 漏检框保留更久（闪没↓、幽灵风险↑）
#   display_smooth_tau ↑ 显示更平滑（抖动↓、显示滞后↑）
PARAMS = {
    "kf_q_pos": {
        "default": 2500.0, "min": 1000.0, "max": 6500.0, "step": 400.0,
        "label": "卡尔曼Q(位移)",
    },
    "kf_r_pos": {
        "default": 25.0, "min": 10.0, "max": 70.0, "step": 4.0,
        "label": "卡尔曼R(观测)",
    },
    "push_extrap_sec": {
        "default": 0.10, "min": 0.06, "max": 0.25, "step": 0.02,
        "label": "推送外推上限s",
    },
    "lost_hide_sec": {
        "default": 0.12, "min": 0.06, "max": 0.24, "step": 0.015,
        "label": "失活隐藏窗口s",
    },
    "display_smooth_tau": {
        "default": 0.028, "min": 0.008, "max": 0.055, "step": 0.004,
        "label": "显示平滑tau",
    },
}
PARAM_ORDER = ["kf_q_pos", "kf_r_pos", "push_extrap_sec",
               "lost_hide_sec", "display_smooth_tau"]

# 综合代价：各指标除以「1 个代价单位」对应的量纲后加权求和（越小越贴合）
WEIGHTS = {
    "lag_ms": (1.0, 25.0),          # 25ms 滞后 = 1
    "jitter_px": (1.0, 10.0),       # 10px@1080p 抖动 = 1
    "edge_px": (1.0, 8.0),          # 8px@1080p 框边偏差 = 1
    "fit_ms": (1.0, 30.0),          # 30ms 外推后贴合时间误差 = 1
    "ghost_ratio": (1.0, 0.25),     # 25% 外推过久 = 1
    "push_lag_ms": (1.0, 25.0),     # 25ms 推送滞后 = 1
    "flicker_pct": (1.0, 3.0),      # 3% 漏检闪没 = 1
    "disp_jitter_px": (1.0, 8.0),   # 8px 显示抖动 = 1
    "disp_lag_ms": (1.0, 20.0),     # 20ms 显示滞后 = 1
}

# 每个可调参数只比较它真正影响的指标：避免无关指标（车流密度波动大的边缘/闪没等）
# 稀释对比灵敏度，A/B 判断更稳。
# fit_ms（外推后的画面贴合）必须参与：之前 kf_q_pos/kf_r_pos 只看检测侧的
# lag_ms/jitter_px，自动校准把 Q/R 从 2500/25 调到 2900/29 时服务端抖动略降，
# 但外推/显示到画面上的时间误差反而从 27.6ms 变差到 58.2ms。
PARAM_METRICS = {
    "kf_q_pos": ("lag_ms", "jitter_px", "fit_ms"),
    "kf_r_pos": ("lag_ms", "jitter_px", "fit_ms"),
    "push_extrap_sec": ("push_lag_ms", "ghost_ratio", "fit_ms"),
    "lost_hide_sec": ("flicker_pct", "ghost_ratio"),
    "display_smooth_tau": ("disp_lag_ms", "disp_jitter_px"),
}

EVAL_SEC = 6.0           # 评估窗口时长（秒）
SETTLE_SEC = 1.2         # 参数变更后的稳定期（不计入评估）
MAX_PASSES = 2           # 最多遍历参数几轮
MAX_STEPS = 3            # 单个参数单方向最多连续试探步数
MIN_REL_IMPROVE = 0.025  # 候选须优于「两个基线窗口中更好的那个」该比例以上才保留
RELOCK_RATIO = 1.35      # 锁定时代价超过最优该倍数视为场景变化
RELOCK_WINDOWS = 3       # 连续几个窗口恶化后重新校准
MIN_WIN_SEC = 4.0        # 有效窗口的最短采样时长
MIN_TRACK_N = 25         # 有效窗口最少轨迹样本数（样本太少比较噪声大，跳过该窗口）
MIN_PUSH_N = 20          # 有效窗口最少推送次数
FIT_MIN_N = 4            # 涉及框位置参数的试探窗口最少贴合样本数（fit_ms 取中位，太少不可信）


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _edge_peak_offset(profile: np.ndarray, edge: float, band: int):
    """在一维梯度投影 profile 的 edge±band 范围内找峰值，返回 峰位-edge（px）。

    峰不显著（太弱或没高出带内中位数）返回 None，避免纹理/背景噪声当边缘。
    """
    n = len(profile)
    lo = max(0, int(round(edge - band)))
    hi = min(n - 1, int(round(edge + band)))
    if hi - lo < 3:
        return None
    seg = profile[lo:hi + 1]
    if seg.size < 3:
        return None
    kernel = np.ones(3, dtype=np.float32) / 3.0
    seg_s = np.convolve(seg, kernel, mode="same")
    idx = int(np.argmax(seg_s))
    peak = float(seg_s[idx])
    med = float(np.median(seg))
    if peak < 1.5 or (med > 1e-6 and peak < med * 1.3):
        return None
    delta = 0.0
    if 0 < idx < len(seg_s) - 1:
        a, b, c = float(seg_s[idx - 1]), float(seg_s[idx]), float(seg_s[idx + 1])
        den = a - 2.0 * b + c
        if abs(den) > 1e-6:
            delta = max(-0.5, min(0.5, 0.5 * (a - c) / den))
    return (lo + idx + delta) - edge


def measure_box_edge_offsets(gray: np.ndarray, boxes, scale: float = 1.0) -> list[float]:
    """测量车辆框四边与图像梯度峰的偏差（返回每个框四边绝对偏差的均值）。

    gray: 单通道检测帧（h×w, uint8），boxes 与 gray 同一坐标系（x, y, w, h）。
    scale: 把帧像素换算到 1080p 基准的系数（1920/frame_w）。
    偏差越大说明框边离物体真实边缘越远（框整体偏移会体现为其中两侧偏差；
    框偏大/偏小则四边都偏）。
    """
    out: list[float] = []
    if gray is None or gray.ndim != 2:
        return out
    H, W = gray.shape[:2]
    for box in boxes or ():
        try:
            x, y, w, h = (float(v) for v in box[:4])
        except Exception:
            continue
        if w < 14.0 or h < 14.0:
            continue
        # 贴画面边的框被裁切，边缘不可见，跳过
        if x <= 1.0 or y <= 1.0 or x + w >= W - 2.0 or y + h >= H - 2.0:
            continue
        mx = max(4, int(round(w * 0.16)))
        my = max(4, int(round(h * 0.16)))
        x0 = max(0, int(round(x)) - mx)
        x1 = min(W, int(round(x + w)) + mx + 1)
        y0 = max(0, int(round(y)) - my)
        y1 = min(H, int(round(y + h)) + my + 1)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        patch = gray[y0:y1, x0:x1].astype(np.float32)
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        # 竖边只统计框高度中间 60% 的行，横边只统计中间 60% 的列，避开四角/背景
        ry0 = max(0, int(round(y + h * 0.2)) - y0)
        ry1 = min(patch.shape[0], int(round(y + h * 0.8)) - y0)
        rx0 = max(0, int(round(x + w * 0.2)) - x0)
        rx1 = min(patch.shape[1], int(round(x + w * 0.8)) - x0)
        if ry1 - ry0 < 4 or rx1 - rx0 < 4:
            continue
        col_prof = np.abs(gx[ry0:ry1, :]).mean(axis=0)
        row_prof = np.abs(gy[:, rx0:rx1]).mean(axis=1)
        exl, exr = x - x0, x + w - x0
        eyt, eyb = y - y0, y + h - y0
        offs = []
        for prof, edge, size in ((col_prof, exl, w), (col_prof, exr, w),
                                 (row_prof, eyt, h), (row_prof, eyb, h)):
            band = max(2, int(round(size * 0.10)))
            off = _edge_peak_offset(prof, edge, band)
            if off is not None:
                offs.append(off)
        if len(offs) >= 2:
            out.append(float(np.mean(np.abs(offs))) * scale)
    return out


class AutoTuner:
    """指标聚合 + 参数闭环优化器（线程安全，可被中继检测/解复用/采样线程并发调用）。"""

    def __init__(self, on_apply=None, enabled: bool = True):
        self._lock = threading.Lock()
        self._on_apply = on_apply
        self.enabled = bool(enabled)
        self.params = {k: float(v["default"]) for k, v in PARAMS.items()}
        # 调试/AB 对比可用的初始参数覆盖（不改默认值，reset 后仍恢复默认）
        for _key, _env in (("kf_q_pos", "CCTV_KF_Q"), ("kf_r_pos", "CCTV_KF_R")):
            _raw = (os.environ.get(_env) or "").strip()
            if _raw:
                try:
                    self.params[_key] = _clamp(float(_raw), PARAMS[_key]["min"],
                                               PARAMS[_key]["max"])
                except ValueError:
                    pass
        self._state = "baseline" if self.enabled else "disabled"
        self._baseline_left = 1
        self._pass = 0
        self._param_idx = 0
        self._tried_opposite = False
        self._accepted_in_pass = False
        self._trial: dict | None = None
        self._pending_trial: tuple | None = None
        self._base_metrics: dict = {}
        self._best_cost = None
        self._last_cost = None
        self._last_metrics: dict = {}
        self._last_counts: dict = {}
        self._last_eval_ts = 0.0
        self._locked_bad = 0
        self._settle_until = 0.0
        self._win_start = time.time()
        self._history: deque = deque(maxlen=12)
        # 原生检测路径下边缘贴合指标是必测项；由 relay 按其是否启用 fast 引擎设置
        self.edge_expected = False
        self._reset_acc()
        self._apply_now()  # 启动时同步一次默认参数，保证模块常量与面板一致

    # ---------- 指标采集 ----------
    def _reset_acc(self) -> None:
        self._acc = {
            "lag_sum": 0.0, "lag_n": 0, "jit_sum": 0.0, "jit_n": 0,
            "hide_n": 0, "new_n": 0, "veh_n": 0, "sec": 0.0,
            "push_n": 0, "ghost_n": 0, "push_lag_sum": 0.0, "push_cnt": 0,
            "edge_sum": 0.0, "edge_n": 0,
            "fit_vals": [],
            "disp_lag_sum": 0.0, "disp_jit_sum": 0.0, "disp_n": 0,
        }

    def _accept(self, now: float) -> bool:
        return now >= self._settle_until

    def record_tracker(self, delta: dict, dt: float, now: float | None = None) -> None:
        """记录一段时间的轨迹质量增量（来自 tracker.quality_totals 的差分）。"""
        now = time.time() if now is None else float(now)
        with self._lock:
            if not self._accept(now):
                return
            a = self._acc
            a["lag_sum"] += float(delta.get("lag_sum") or 0.0)
            a["lag_n"] += int(delta.get("lag_n") or 0)
            a["jit_sum"] += float(delta.get("jit_sum") or 0.0)
            a["jit_n"] += int(delta.get("jit_n") or 0)
            a["hide_n"] += int(delta.get("hide_n") or 0)
            a["new_n"] += int(delta.get("new_n") or 0)
            a["veh_n"] += int(delta.get("veh_n") or 0)
            a["sec"] += max(0.0, min(float(dt or 0.0), 2.0))

    def record_push(self, n_targets: int, n_ghost: int, push_lag_ms: float,
                    now: float | None = None) -> None:
        now = time.time() if now is None else float(now)
        with self._lock:
            if not self._accept(now):
                return
            a = self._acc
            a["push_n"] += max(0, int(n_targets))
            a["ghost_n"] += max(0, int(n_ghost))
            a["push_lag_sum"] += max(0.0, float(push_lag_ms))
            a["push_cnt"] += 1

    def record_edge(self, offsets, now: float | None = None) -> None:
        now = time.time() if now is None else float(now)
        with self._lock:
            if not self._accept(now):
                return
            a = self._acc
            for v in offsets or ():
                try:
                    fv = float(v)
                except Exception:
                    continue
                if 0.0 <= fv <= 200.0:
                    a["edge_sum"] += fv
                    a["edge_n"] += 1

    def record_fit(self, errors_ms, now: float | None = None) -> None:
        """记录外推后框相对图像边缘的时间误差样本（毫秒，取绝对值）。"""
        now = time.time() if now is None else float(now)
        with self._lock:
            if not self._accept(now):
                return
            vals = self._acc["fit_vals"]
            if len(vals) > 400:
                return
            for v in errors_ms or ():
                try:
                    fv = abs(float(v))
                except Exception:
                    continue
                if math.isfinite(fv) and fv <= 400.0:
                    vals.append(fv)

    def record_display(self, lag_ms: float, jitter_px: float, n: int = 1,
                       now: float | None = None) -> None:
        now = time.time() if now is None else float(now)
        try:
            lag = float(lag_ms)
            jit = float(jitter_px)
            cnt = max(1, int(n))
        except Exception:
            return
        if not (math.isfinite(lag) and math.isfinite(jit)):
            return
        with self._lock:
            if not self._accept(now):
                return
            a = self._acc
            a["disp_lag_sum"] += lag * cnt
            a["disp_jit_sum"] += jit * cnt
            a["disp_n"] += cnt

    # ---------- 指标与代价 ----------
    def _calc_metrics(self):
        a = self._acc
        metrics: dict = {}
        if a["lag_n"] > 0:
            metrics["lag_ms"] = a["lag_sum"] / a["lag_n"]
        if a["jit_n"] > 0:
            metrics["jitter_px"] = a["jit_sum"] / a["jit_n"]
        if a["edge_n"] > 0:
            metrics["edge_px"] = a["edge_sum"] / a["edge_n"]
        fit_vals = sorted(v for v in a["fit_vals"] if math.isfinite(v))
        if fit_vals:
            # 取中位而非均值：边缘峰偶尔被邻车/运动模糊带偏，均值会被单个离群样本拉大
            n_fit = len(fit_vals)
            metrics["fit_ms"] = (fit_vals[n_fit // 2] if n_fit % 2
                                 else 0.5 * (fit_vals[n_fit // 2 - 1] + fit_vals[n_fit // 2]))
        if a["push_n"] > 0:
            metrics["ghost_ratio"] = a["ghost_n"] / a["push_n"]
        if a["push_cnt"] > 0:
            metrics["push_lag_ms"] = a["push_lag_sum"] / a["push_cnt"]
        if a["veh_n"] > 0:
            # 漏检闪没比例（每 100 次车辆检测更新），按车辆更新数归一，车流密度变化不影响
            metrics["flicker_pct"] = a["hide_n"] / a["veh_n"] * 100.0
        if a["disp_n"] > 0:
            metrics["disp_jitter_px"] = a["disp_jit_sum"] / a["disp_n"]
            metrics["disp_lag_ms"] = a["disp_lag_sum"] / a["disp_n"]
        counts = {
            "lag_n": a["lag_n"], "jit_n": a["jit_n"], "edge_n": a["edge_n"],
            "fit_n": len(a["fit_vals"]),
            "push_n": a["push_n"], "push_cnt": a["push_cnt"], "hide_n": a["hide_n"],
            "new_n": a["new_n"], "veh_n": a["veh_n"], "disp_n": a["disp_n"],
            "sec": round(a["sec"], 2),
        }
        valid = (a["sec"] >= MIN_WIN_SEC
                 and a["lag_n"] >= MIN_TRACK_N
                 and a["jit_n"] >= MIN_TRACK_N
                 and a["push_cnt"] >= MIN_PUSH_N
                 and (not self.edge_expected or a["edge_n"] >= 1))
        return metrics, counts, valid

    @staticmethod
    def _cost(metrics: dict, base: dict | None = None) -> float:
        """综合代价（全指标，状态展示用）。base 给定时缺失指标用基线值代入。"""
        total = 0.0
        for key, (w, unit) in WEIGHTS.items():
            v = metrics.get(key)
            if v is None and base is not None:
                v = base.get(key)
            if v is None:
                continue
            total += abs(float(v)) / unit * w
        return total

    @staticmethod
    def _param_cost(param: str, metrics: dict, base: dict | None = None) -> float:
        """某参数专属代价：只算该参数影响的指标（A/B 对比用）。"""
        total = 0.0
        for key in PARAM_METRICS.get(param, tuple(WEIGHTS)):
            v = metrics.get(key)
            if v is None and base is not None:
                v = base.get(key)
            if v is None:
                continue
            w, unit = WEIGHTS[key]
            total += abs(float(v)) / unit * w
        return total

    # ---------- 参数应用 ----------
    def _apply_now(self) -> None:
        cb = self._on_apply
        if cb is None:
            return
        try:
            cb(dict(self.params))
        except Exception:
            log.debug("自动校准参数应用失败", exc_info=True)

    def _settle(self, now: float) -> None:
        self._settle_until = now + SETTLE_SEC
        self._win_start = self._settle_until
        self._reset_acc()

    def _set_param_locked(self, name: str, value: float, now: float) -> None:
        self.params[name] = _clamp(value, PARAMS[name]["min"], PARAMS[name]["max"])
        self._settle(now)
        self._apply_now()

    # ---------- 优化状态机 ----------
    def tick(self, now: float | None = None) -> None:
        """周期性调用：窗口到点就评估一次并推进优化状态机。"""
        now = time.time() if now is None else float(now)
        with self._lock:
            if now < self._settle_until:
                return
            if now - self._win_start < EVAL_SEC:
                return
            metrics, counts, valid = self._calc_metrics()
            self._reset_acc()
            self._win_start = now
            if not valid:
                return
            # 测显示平滑参数时必须有浏览器上报样本，否则该窗口作废等待
            if (self._state in ("cand", "back") and self._trial
                    and self._trial.get("param") == "display_smooth_tau"
                    and int(counts.get("disp_n") or 0) < 8):
                return
            # 涉及框位置的参数（KF Q/R、外推上限）必须看外推后的画面贴合，贴合样本
            # 太少时中位误差不可靠，该窗口作废等待（原生引擎下 edge_expected=True，
            # 与原有 edge_n 必测要求一致）
            if (self._state in ("cand", "back") and self._trial
                    and self.edge_expected
                    and self._trial.get("param") in ("kf_q_pos", "kf_r_pos",
                                                     "push_extrap_sec")
                    and int(counts.get("fit_n") or 0) < FIT_MIN_N):
                return
            cost_raw = self._cost(metrics)
            self._last_metrics = metrics
            self._last_counts = counts
            self._last_eval_ts = now
            # 状态面板统一显示全指标综合代价
            self._last_cost = cost_raw
            if not self.enabled:
                return
            if self._state == "baseline":
                self._pick_and_start_locked(metrics, cost_raw, counts, now)
            elif self._state == "cand":
                if self._trial is None:
                    self._state = "baseline"
                    return
                self._trial["cand_metrics"] = dict(metrics)
                self._trial["cand_counts"] = dict(counts)
                # 回到原值采一个对称的回滚窗口
                self._set_param_locked(self._trial["param"], self._trial["from"], now)
                self._state = "back"
            elif self._state == "back":
                if self._trial is None:
                    self._state = "baseline"
                    return
                self._evaluate_trial_locked(metrics, counts, now)
            elif self._state == "locked":
                if self._best_cost and cost_raw > self._best_cost * RELOCK_RATIO:
                    self._locked_bad += 1
                    if self._locked_bad >= RELOCK_WINDOWS:
                        log.info("自动校准：代价持续恶化 %.2f > %.2f，重新开始校准",
                                 cost_raw, self._best_cost)
                        self._restart_search_locked(now)
                else:
                    self._locked_bad = 0

    def _pick_and_start_locked(self, a0_metrics: dict, a0_cost: float,
                               counts: dict, now: float) -> None:
        """有一个当前参数下的基线窗口后：挑选下一个待试探参数并开始候选窗口。"""
        pending = self._pending_trial
        self._pending_trial = None
        if pending is not None:
            param, direction, steps = pending
            if self._start_trial_locked(param, direction, steps,
                                        a0_metrics, a0_cost, now):
                return
            self._param_idx += 1
            self._tried_opposite = False
        while self._param_idx < len(PARAM_ORDER):
            name = PARAM_ORDER[self._param_idx]
            # 显示层参数需要浏览器上报样本，没有样本就跳过
            if name == "display_smooth_tau" and int(counts.get("disp_n") or 0) < 8:
                self._param_idx += 1
                self._tried_opposite = False
                continue
            cur = self.params[name]
            step = float(PARAMS[name]["step"])
            cand = _clamp(cur + step, PARAMS[name]["min"], PARAMS[name]["max"])
            if abs(cand - cur) < 1e-9:
                cand = _clamp(cur - step, PARAMS[name]["min"], PARAMS[name]["max"])
            if abs(cand - cur) < 1e-9:
                self._param_idx += 1
                self._tried_opposite = False
                continue
            break
        if self._param_idx >= len(PARAM_ORDER):
            if self._accepted_in_pass and self._pass + 1 < MAX_PASSES:
                self._pass += 1
                self._param_idx = 0
                self._accepted_in_pass = False
                self._tried_opposite = False
                return self._pick_and_start_locked(a0_metrics, a0_cost, counts, now)
            self._state = "locked"
            self._trial = None
            self._best_cost = a0_cost
            self._last_cost = a0_cost
            self._base_metrics = dict(a0_metrics)
            self._locked_bad = 0
            log.info("自动校准收敛：代价 %.3f", a0_cost)
            return
        name = PARAM_ORDER[self._param_idx]
        self._tried_opposite = False
        if not self._start_trial_locked(name, 1, 1, a0_metrics, a0_cost, now):
            if not self._start_trial_locked(name, -1, 1, a0_metrics, a0_cost, now):
                self._param_idx += 1
                return self._pick_and_start_locked(a0_metrics, a0_cost, counts, now)

    def _start_trial_locked(self, name: str, direction: int, steps: int,
                            a0_metrics: dict, a0_cost: float, now: float) -> bool:
        cur = self.params[name]
        step = float(PARAMS[name]["step"])
        cand = _clamp(cur + direction * step, PARAMS[name]["min"], PARAMS[name]["max"])
        if abs(cand - cur) < 1e-9:
            return False
        self._trial = {
            "param": name, "from": cur, "to": cand, "dir": int(direction),
            "steps": int(steps), "a0_metrics": dict(a0_metrics),
            "a0_cost": float(a0_cost), "cand_metrics": None, "cand_counts": None,
        }
        self._state = "cand"
        self._set_param_locked(name, cand, now)
        return True

    def _evaluate_trial_locked(self, metrics: dict, counts: dict, now: float) -> None:
        tr = self._trial
        param = tr["param"]
        base_m = tr["a0_metrics"]
        cand_m = tr.get("cand_metrics") or {}
        cand_cost = self._param_cost(param, cand_m, base_m)
        back_cost = self._param_cost(param, metrics, base_m)
        a0_cost = self._param_cost(param, base_m)
        # 严格基线：候选必须击败「两个原值窗口里更好的那个」，否则回滚
        # （窗口间车流波动常让一个原值窗口天然偏低，用均值会误接受噪声）
        a_cost = min(a0_cost, back_cost)
        improved = cand_cost < a_cost - max(0.008, a_cost * MIN_REL_IMPROVE)
        self._push_history(tr, a_cost, cand_cost, improved)
        if improved:
            self._accepted_in_pass = True
            self._best_cost = self._cost(cand_m)
            self._base_metrics = dict(cand_m)
            log.info("自动校准：%s %.4g → %.4g 代价 %.3f → %.3f（保留，a0=%.3f back=%.3f）",
                     tr["param"], tr["from"], tr["to"], a_cost, cand_cost,
                     a0_cost, back_cost)
            # 接受：把参数重新设到候选值，并在该值下采基线窗口再继续
            self._set_param_locked(tr["param"], tr["to"], now)
            if int(tr["steps"]) < MAX_STEPS:
                self._pending_trial = (tr["param"], int(tr["dir"]), int(tr["steps"]) + 1)
            else:
                self._pending_trial = None
                self._param_idx += 1
                self._tried_opposite = False
            self._trial = None
            self._state = "baseline"
            return
        log.info("自动校准：%s %.4g → %.4g 代价 %.3f → %.3f（回滚，a0=%.3f back=%.3f）",
                 tr["param"], tr["from"], tr["to"], a_cost, cand_cost,
                 a0_cost, back_cost)
        # 此时参数已在上一步回滚到 from，本窗口就是 from 下的样本，可直接作基线
        back_raw = self._cost(metrics)
        if not self._tried_opposite:
            self._tried_opposite = True
            self._trial = None
            if self._start_trial_locked(tr["param"], -int(tr["dir"]), 1,
                                        metrics, back_raw, now):
                return
        self._param_idx += 1
        self._tried_opposite = False
        self._trial = None
        self._pick_and_start_locked(metrics, back_raw, counts, now)

    def _push_history(self, tr: dict, before_cost: float, after_cost: float,
                      accepted: bool) -> None:
        self._history.append({
            "ts": round(time.time(), 1),
            "param": tr["param"],
            "from": round(float(tr["from"]), 4),
            "to": round(float(tr["to"]), 4),
            "cost_before": round(float(before_cost), 3),
            "cost_after": round(float(after_cost), 3),
            "accepted": bool(accepted),
        })

    def _restart_search_locked(self, now: float) -> None:
        """从当前参数重新开始一轮搜索（锁定后场景变化 / 手动重新校准）。"""
        self._state = "baseline"
        self._baseline_left = 1
        self._pass = 0
        self._param_idx = 0
        self._accepted_in_pass = False
        self._tried_opposite = False
        self._trial = None
        self._pending_trial = None
        self._locked_bad = 0
        self._settle_until = now
        self._win_start = now
        self._reset_acc()

    # ---------- 控制与状态 ----------
    def is_locked(self) -> bool:
        """是否已收敛进入锁定监测（日常可降低边缘/贴合采样频率）。"""
        with self._lock:
            return self._state == "locked"


    def control(self, enabled: bool | None = None, reset: bool = False,
                reoptimize: bool = False) -> dict:
        now = time.time()
        with self._lock:
            if reset:
                self.params = {k: float(v["default"]) for k, v in PARAMS.items()}
                self._history.clear()
                self._base_metrics = {}
                self._best_cost = None
                self._last_cost = None
                self._last_metrics = {}
                self._last_counts = {}
                self._restart_search_locked(now)
                self._apply_now()
            if reoptimize:
                self._restart_search_locked(now)
            if enabled is not None and bool(enabled) != self.enabled:
                self.enabled = bool(enabled)
                if self.enabled:
                    self._restart_search_locked(now)
                else:
                    self._trial = None
                    self._pending_trial = None
                    self._state = "disabled"
            return {"ok": True, "status": self._status_locked()}

    def status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict:
        m = {k: round(float(v), 3) for k, v in self._last_metrics.items()
             if isinstance(v, (int, float)) and math.isfinite(float(v))}
        tr = None
        if self._trial:
            trial = self._trial
            tr = {
                "param": trial["param"],
                "from": round(float(trial["from"]), 4),
                "to": round(float(trial["to"]), 4),
                "dir": int(trial["dir"]),
                "steps": int(trial["steps"]),
                "base_cost": round(float(trial["a0_cost"]), 3),
            }
        return {
            "available": True,
            "enabled": self.enabled,
            "state": self._state,
            "cost": round(float(self._last_cost), 3) if self._last_cost is not None else None,
            "best_cost": round(float(self._best_cost), 3) if self._best_cost is not None else None,
            "pass": self._pass,
            "param_index": self._param_idx,
            "trial": tr,
            "params": {k: round(float(v), 4) for k, v in self.params.items()},
            "bounds": {k: [float(v["min"]), float(v["max"])] for k, v in PARAMS.items()},
            "labels": {k: str(v["label"]) for k, v in PARAMS.items()},
            "metrics": m,
            "samples": dict(self._last_counts),
            "history": list(self._history)[-8:],
            "updated": round(float(self._last_eval_ts), 2),
        }
