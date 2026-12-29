# -*- coding: utf-8 -*-
"""轻量 IoU 跟踪器：给目标分配稳定 ID，并缓存车牌结果避免重复 OCR。"""
from __future__ import annotations

import math
from collections import deque

from .detector import CN_NAMES
from .motion import (
    CMC_DEADBAND, CMC_ENABLED, CMC_GAIN, CMC_MAX_CORR_RATIO,
    FLOW_BLEND, FLOW_ENABLED, FLOW_MAX_CORR_RATIO, FLOW_MAX_GAP, FLOW_MIN_GAP,
    FLOW_TRUST_RATIO,
)

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}
STALE_SEC = 12.0  # 失活轨迹保留时长：够画面里短暂遮挡后重连，又不至于无限堆积
EXTRAP_MAX_SEC = 0.25  # 单次快照最多外推多久：漏检期间速度沿用旧值，推太久框会飞
# 车辆检测断档超过这个窗口就不再作为活动目标推送：沿用旧速度外推/停在原处的
# 「幽灵框」在车已经开走或视角大变后仍挂在画面上，等恢复检测再瞬移回来，
# 看起来就是框在乱抖。窗口按当前检测帧间隔自适应：60fps 约 0.12s（7 帧），
# 低帧率放宽到 3~4 个帧间隔，保证短暂漏检/遮挡不会闪没；轨迹本身保留
# STALE_SEC 秒用于找回，ID 与车牌缓存都不丢。
LOST_HIDE_SEC = 0.12  # 车辆失活窗口下限（秒）
LOST_HIDE_FRAMES = 3.0  # 车辆失活窗口 = 帧间隔 × 该倍数
LOST_HIDE_SMALL_SEC = 0.16  # 远景小框检测更不稳，留稍长窗口
LOST_HIDE_SMALL_FRAMES = 4.0
SPEED_MAX = 1800.0  # 速度估计上限（px/s，1080p 基准）：超过视为误检抖动
# 中心距离兜底匹配：先用 IoU 接，接不上再按预测中心距离接（取最近者）。
# 普通过程只允许刚漏检一两帧；失活轨迹重新找回允许更长的预测间隔。
BY_DIST_MAX_GAP = 0.25
LOST_DIST_MAX_GAP = 1.2
# 失活轨迹参与重匹配的候选上限：密集车流 12 秒保留期里可能累积上百条失活轨迹，
# 每帧全量做 IoU/距离匹配会吃掉十几毫秒；只取最近丢失的这么多条足够接回短暂遮挡的车。
LOST_MATCH_MAX = 40
# 小目标（远景小车）漏检后不沿用旧速度长推：像素速度本来就不准，推久了框
# 会悬在空处。按 1080p 归一化框宽分档给外推上限（秒），超过就停在最后检测位置。
EXTRAP_CAP_SMALL = (90.0, 0.15)
EXTRAP_CAP_MID = (160.0, 0.15)
EXTRAP_CAP_LARGE = (260.0, 0.30)
EXTRAP_EXIT_RATIO = 0.25  # 出画判定时速度位移按框尺寸限幅，避免噪声速度误判出画
# 逐轴常速度卡尔曼滤波：中心 (cx,cy)、宽高 (w,h) 各一个 2D 状态 [位置, 速度]。
# 原生检测框逐帧抖动很大（4K 实测中心/宽高单帧可跳几十像素、宽高差 20~30%），
# 直接跟随会疯狂抖动，强 EMA 又会固定滞后、滞后补偿不准时框偏出车身；
# 常速度卡尔曼对匀速目标零滞后、加减速 1~2 帧跟上，同时把抖动压到 ±10px 级。
# 实测旧参数 (Q=1000/R=45) 对持续加速/转弯的近车会固定落后几十像素（2K 画面可见），
# 现提高过程噪声、降低观测噪声：加速度 600px/s² 滞后 24→5px，抖动增量经前端显示
# 低通平滑后可忽略。
KF_Q_POS = 2500.0     # 中心加速度噪声标准差（px/s²）
KF_R_POS = 25.0       # 中心观测噪声标准差（px）
KF_Q_SIZE = 600.0     # 宽高加速度噪声标准差（px/s²）
KF_R_SIZE = 15.0      # 宽高观测噪声标准差（px）
KF_VEL_INIT = 1500.0  # 初始速度标准差（px/s）
KF_SIZE_VEL_INIT = 500.0
KF_MAX_DT = 0.20      # 距上次更新超过该时长：旧速度不可信，按新检测重置滤波
KF_SIZE_MEDIAN = 3  # 宽高观测做 3 帧中值滤波：抑制单帧尺寸突跳/交替抖动
KF_GATE_RATIO = 0.5   # 观测偏离预测超过 框尺寸×该比例 视为偶发离群框/串号，跳过本次更新
SIZE_EXTRAP_RATIO = 0.06  # 宽高外推最多变化当前尺寸的该比例（抑制尺寸速度噪声把框拉变形）
PLATE_REL_RATE = 1.2  # 车牌相对位置向新定位平滑移动的最大速度（车身归一化比例/秒）
CONFIRM_MIN_SPAN = 0.08  # 车辆建轨确认至少跨过的时长（秒），过滤 2~3 帧就消失的误检闪框
CONFIRM_SIGN_MIN_SPAN = 0.22  # 红绿灯/路牌等非车辆类别需要更久的连续命中才算真目标
NONVEH_HIDE_SEC = 0.30  # 非车辆目标丢失后保留时长：云朵/护栏偶发误检不长时间挂在天空


def set_kf_params(q_pos: float | None = None, r_pos: float | None = None) -> None:
    """运行期设置中心卡尔曼 Q/R（自动校准用）：新轨迹与缺口重建都读模块级常量。"""
    global KF_Q_POS, KF_R_POS
    if q_pos is not None:
        KF_Q_POS = max(100.0, float(q_pos))
    if r_pos is not None:
        KF_R_POS = max(1.0, float(r_pos))


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def containment(a, b) -> float:
    """交集占较小框面积的比例（一个框被另一个框包住多少）。"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller > 0 else 0.0


# 车辆框相对上次定位车牌时的宽度/宽高比变化超过阈值，就重新定位一次车牌：
# 车辆驶近/驶远时视角会从正后方变成斜后方，车牌在车身框里的相对位置会变，
# 一直用旧的归一化位置会让黄框飘到车顶/车尾外。只用宽度判断的话，车辆转弯/
# 横向移动导致宽高比明显变化（宽度几乎不变）时不会触发重定位，黄框会停在旧位置。
PLATE_STALE_RATIO = 0.2       # 宽度变化阈值
PLATE_STALE_ASPECT = 0.12     # 宽高比变化阈值（车辆转弯/侧身时优先触发）


def plate_stale(track) -> bool:
    """判断车牌位置是否因车辆框缩放/视角变化而漂移，需要重新定位。"""
    ref_w = getattr(track, "plate_ref_w", 0.0)
    if ref_w <= 0 or not (getattr(track, "plate_bbox", None) or getattr(track, "plate_quad_rel", None)):
        return False
    w, h = track.bbox[2], track.bbox[3]
    if abs(w - ref_w) / ref_w > PLATE_STALE_RATIO:
        return True
    ref_h = getattr(track, "plate_ref_h", 0.0)
    if ref_h > 0 and h > 0:
        ar_ratio = (w / h) / (ref_w / ref_h)
        if abs(ar_ratio - 1.0) > PLATE_STALE_ASPECT:
            return True
    return False


def _step_toward(old, new, max_step):
    """把嵌套列表/标量 old 逐项向 new 移动最多 max_step（数值量纲统一为归一化比例）。"""
    if old is None or new is None or len(old) != len(new):
        return new
    out = []
    for ov, nv in zip(old, new):
        if isinstance(ov, (list, tuple)) and isinstance(nv, (list, tuple)) and len(ov) == len(nv):
            out.append(_step_toward(ov, nv, max_step))
            continue
        try:
            o = float(ov)
            n = float(nv)
        except (TypeError, ValueError):
            out.append(nv)
            continue
        d = max(-max_step, min(max_step, n - o))
        out.append(o + d)
    return out


def _move_plate_rel(track, ts: float, rate: float = PLATE_REL_RATE) -> None:
    """车牌相对位置向目标平滑滑动：OCR 重定位结果先存成目标值，再按固定速度
    逐帧逼近，避免一次把黄框跳到车身另一处；无新目标时保持不变。"""
    rel_tgt = getattr(track, "plate_rel_target", None)
    quad_tgt = getattr(track, "plate_quad_rel_target", None)
    if rel_tgt is None and quad_tgt is None:
        return
    if not ts or ts <= 0:
        return
    last_t = getattr(track, "plate_rel_t", 0.0)
    if last_t <= 0.0:
        track.plate_rel_t = ts
        return
    dt = ts - last_t
    if dt <= 0:
        return
    track.plate_rel_t = ts
    step = rate * min(dt, 0.2)
    if rel_tgt is not None:
        track.plate_rel = _step_toward(getattr(track, "plate_rel", None), rel_tgt, step)
    if quad_tgt is not None:
        track.plate_quad_rel = _step_toward(
            getattr(track, "plate_quad_rel", None), quad_tgt, step)


def project_plate(track) -> None:
    """把缓存的车牌位置按当前车辆框重新投影。

    车牌位置存的是相对车辆框的归一化坐标（0~1 的 u/v 比例），
    车辆靠近/远离时检测框会变大变小，车牌在车身上的相对位置不变、
    尺寸跟着放大缩小；如果只按左上角平移，车一开近车牌框就落到车身外面。
    """
    # 有新定位目标时先平滑推进一帧（用检测时间戳作时钟，每帧调用一次）
    _move_plate_rel(track, float(getattr(track, "detect_ts", 0.0) or 0.0))
    quad_rel = getattr(track, "plate_quad_rel", None)
    if quad_rel:
        vx, vy, vw, vh = track.bbox
        quad = [[vx + u * vw, vy + v * vh] for u, v in quad_rel]
        track.plate_quad = quad
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        track.plate_bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
        return
    rel = getattr(track, "plate_rel", None)
    if rel:
        vx, vy, vw, vh = track.bbox
        ru, rv, rw, rh = rel
        track.plate_bbox = [vx + ru * vw, vy + rv * vh, rw * vw, rh * vh]


class AxisKF:
    """一维常速度卡尔曼滤波：状态 [位置, 速度]，只测位置（纯 Python，运算量极小）。"""

    __slots__ = ("pos", "vel", "p00", "p01", "p11", "q", "r")

    def __init__(self, z: float, q: float, r: float, vel_std: float):
        self.pos = float(z)
        self.vel = 0.0
        # 观测噪声方差：q 与 r 都按「标准差」传入，协方差统一用方差量纲，
        # 否则 R 偏小会让滤波过度相信带噪观测（速度增益 >1，速度噪声被放大）
        self.r = float(r) ** 2
        self.p00 = self.r
        self.p01 = 0.0
        self.p11 = float(vel_std) ** 2
        self.q = float(q)

    def predict(self, dt: float) -> None:
        self.pos += self.vel * dt
        q2 = self.q * self.q
        p00 = self.p00 + dt * (2.0 * self.p01 + dt * self.p11) + q2 * dt ** 4 / 4.0
        p01 = self.p01 + dt * self.p11 + q2 * dt ** 3 / 2.0
        p11 = self.p11 + q2 * dt * dt
        self.p00, self.p01, self.p11 = p00, p01, p11

    def update(self, z: float) -> None:
        s = self.p00 + self.r
        k0 = self.p00 / s
        k1 = self.p01 / s
        y = z - self.pos
        self.pos += k0 * y
        self.vel += k1 * y
        p01_old, p11_old = self.p01, self.p11
        self.p00 = (1.0 - k0) * self.p00
        self.p01 = (1.0 - k0) * p01_old
        self.p11 = p11_old - k1 * p01_old

    def predicted(self, dt: float) -> float:
        return self.pos + self.vel * dt


class Track:
    def __init__(self, tid: int, det: dict, now: float):
        self.id = tid
        self.cls = det["cls"]
        self.label = det["label"]
        self.conf = det["conf"]
        # 类别历史：车辆间跨类匹配时，单帧误判（卡车被认成公交车）不能直接改标签。
        # 记录被确认后每帧的检测类别与置信度，取加权多数票作为显示的类别。
        # 首帧按置信度给初始票，后续帧每票 1.0、旧票每帧衰减 0.9。
        self._cls_votes: dict[str, float] = {
            det["cls"]: max(0.5, float(det.get("conf") or 0.5))
        } if det.get("cls") else {}
        self.bbox = list(det["bbox"])
        self.first_seen = now
        self.last_seen = now
        self.hits = 1
        self.frames = 1
        self.plate = None
        self.plate_conf = 0.0
        self.plate_valid = False
        self.plate_bbox = None
        # 车牌相对车辆框的归一化位置 [u, v, w, h]（0~1），车辆框缩放时跟着缩放
        self.plate_rel = None
        # 车牌 4 角点相对车辆框的归一化偏移 [[u, v] x 4]，随车辆框缩放
        self.plate_quad_rel = None
        self.plate_quad = None
        # 车牌相对位置的目标值：新定位写入目标，由 project_plate 按 PLATE_REL_RATE
        # 平滑滑动到目标，黄框既跟得上视角变化又不会一次跳半个车身
        self.plate_rel_target = None
        self.plate_quad_rel_target = None
        self.plate_rel_t = 0.0
        # 轨迹级 OCR 多帧投票：最近若干次合法读牌 (归一化号码, 置信度, 原文)
        self.plate_votes = []
        self.plate_jpeg = None
        # 定位到当前车牌位置时的车辆框宽度：车身缩放超过 PLATE_STALE_RATIO
        # 后需要重新定位车牌，避免归一化位置随视角变化越飘越远
        self.plate_ref_w = 0.0
        self.plate_ref_h = 0.0
        self.ocr_attempts = 0
        self.ocr_last = 0.0
        self.active = True
        # 是否已过建轨确认（连续命中 confirm_hits 帧），未确认的轨迹不对外输出
        self.confirmed = False
        # 目标中心速度（像素/秒）：由卡尔曼滤波状态给出，供匹配/外推/前端插值使用
        self.vel = [0.0, 0.0]
        self.vel_ts = now
        # 检测帧间隔（由 Tracker 每帧写入）：缺口重匹配时判断是否漏检
        self.frame_dt = 1.0 / 30.0
        # 逐轴卡尔曼状态（中心/宽高）：平滑检测抖动、估计速度
        self._kf_t = now
        # 宽高原始观测的最近几帧，做中值滤波后再进卡尔曼，挡掉单帧尺寸突跳
        self._size_hist = deque(maxlen=KF_SIZE_MEDIAN)
        _bx, _by, _bw, _bh = det["bbox"]
        self._kf_cx = AxisKF(_bx + _bw * 0.5, KF_Q_POS, KF_R_POS, KF_VEL_INIT)
        self._kf_cy = AxisKF(_by + _bh * 0.5, KF_Q_POS, KF_R_POS, KF_VEL_INIT)
        self._kf_w = AxisKF(max(_bw, 1.0), KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT)
        self._kf_h = AxisKF(max(_bh, 1.0), KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT)
        # 最近一帧检测的码流时间戳：检测框 bbox 对应的时刻。匹配与外推都以它
        # 为基准，不能用墙上时钟（检测耗时会让两者相差一个推理周期）。
        self.detect_ts = now
        # 首次检测到的码流时间：建轨确认还要求跨过 CONFIRM_MIN_SPAN，过滤闪框
        self.first_detect_ts = now
        # 源分辨率相对 1080p 的缩放：box 宽/外推档位都按它归一化，
        # 4K 源里框和抖动都是 2 倍像素，不能拿 1080p 的阈值直接套
        self.px_scale = 1.0
        # 雷达匹配结果（由 app/radar.py 写入）：目标 ID、地面坐标（米）、速度（m/s）
        self.radar_id = None
        self.radar_x = 0.0
        self.radar_y = 0.0
        self.radar_vx = 0.0
        self.radar_vy = 0.0
        self.radar_match_ts = 0.0  # 本次绑定匹配到的时间（码流/检测时刻）
        self.radar_seen_ts = 0.0   # 雷达目标最后一次上报时刻
        # 画面接地点反投影得到的地面坐标（米）：已标定时由 app/radar.py 写入，
        # 没有雷达匹配的普通车辆也能用来驱动 3D 道路模拟
        self.ground_x = None
        self.ground_y = None
        self.ground_ts = 0.0
        # 运动估计（CMC/光流补帧）与相机速度：由 Tracker 每帧刷新
        self._motion = None
        self._cam_now = [0.0, 0.0]
        self._cam_at_det = [0.0, 0.0]
        # 自动校准用：最近一次卡尔曼新息 (ex, ey, vx, vy)（观测-预测，更新前记录）；
        # 缺口重建/门控拒绝/重置时保持 None，不计入质量样本
        self._last_innov = None
        # 自动校准用：上一次输出中心与滤波速度，计算逐帧输出残差（抖动）
        self._q_prev = None
        # 预测框缓存 (ts, bbox)：同帧多处查询复用，更新检测/参数时置空
        self._pred_cache = None

    def predict_bbox(self, ts: float) -> list[float]:
        # 同一时刻的预测框在跟踪匹配/查重/快照/外推推送里会被反复问多次（密集车流
        # 下每帧上百次）。缓存最近一次结果，把重复的 KF 外推 + 光流查询/相机补偿省掉。
        c = self._pred_cache
        if c is not None and c[0] == ts:
            return c[1]
        res = self._predict_bbox(ts)
        self._pred_cache = (ts, res)
        return res

    def _predict_bbox(self, ts: float) -> list[float]:
        dt = ts - self._kf_t
        if dt <= 1e-6:
            return self.bbox
        dt = min(dt, 1.2)  # 轨迹丢失后限制外推时长，避免框飞走
        w0, h0 = self._kf_w.pos, self._kf_h.pos
        # 检测断档（>50ms）时优先用稀疏光流测量车辆从检测帧到目标帧的实际位移，
        # 比匀速外推更贴近车辆加减速/转弯；光流失效再退回卡尔曼外推
        gap = ts - self.detect_ts
        motion = self._motion
        if FLOW_ENABLED and motion is not None and FLOW_MIN_GAP <= gap <= FLOW_MAX_GAP \
                and self.cls in VEHICLE_CLASSES:
            try:
                sh = motion.local_shift(self.bbox, self.detect_ts, ts)
            except Exception:
                sh = None
            if sh is not None:
                # 光流位移与卡尔曼外推小幅融合：差异过大说明低分辨率光流被遮挡/
                # 跟丢，弃用本次光流；修正幅度限制在框尺寸 6% 内，防止采样抖动
                kdx = self._kf_cx.vel * dt
                kdy = self._kf_cy.vel * dt
                corr_x = sh[0] - kdx
                corr_y = sh[1] - kdy
                trust = max(w0, h0) * FLOW_TRUST_RATIO
                if abs(corr_x) <= trust and abs(corr_y) <= trust:
                    mx = max(w0, h0) * FLOW_MAX_CORR_RATIO
                    corr_x = max(-mx, min(mx, corr_x))
                    corr_y = max(-mx, min(mx, corr_y))
                    cx = self._kf_cx.pos + kdx + FLOW_BLEND * corr_x
                    cy = self._kf_cy.pos + kdy + FLOW_BLEND * corr_y
                    return [cx - w0 * 0.5, cy - h0 * 0.5, max(w0, 1.0), max(h0, 1.0)]
        cx = self._kf_cx.pos + self._kf_cx.vel * dt
        cy = self._kf_cy.pos + self._kf_cy.vel * dt
        # 相机运动补偿：卡尔曼速度反映的是上次检测时的画面速度，相机速度变化时
        # 用当前与检测时的相机速度差补一段位移（匀速相机运动时差值为 0，不重复计数）
        if CMC_ENABLED:
            dvx = self._cam_now[0] - self._cam_at_det[0]
            dvy = self._cam_now[1] - self._cam_at_det[1]
            band = CMC_DEADBAND * max(self.px_scale, 1.0)
            if abs(dvx) <= band:
                dvx = 0.0
            else:
                dvx -= math.copysign(band, dvx)
            if abs(dvy) <= band:
                dvy = 0.0
            else:
                dvy -= math.copysign(band, dvy)
            mx = max(w0, h0) * CMC_MAX_CORR_RATIO
            cx += max(-mx, min(mx, CMC_GAIN * dvx * dt))
            cy += max(-mx, min(mx, CMC_GAIN * dvy * dt))
        # 宽高同样按卡尔曼速度外推：近车驶来/远去时框尺寸变化很快，只外推中心
        # 会让框比车偏小/偏大；限幅在当前尺寸 ±6%，尺寸速度噪声不会把框拉变形
        w = w0 + self._kf_w.vel * dt
        h = h0 + self._kf_h.vel * dt
        w = max(w0 * (1 - SIZE_EXTRAP_RATIO), min(w0 * (1 + SIZE_EXTRAP_RATIO), w))
        h = max(h0 * (1 - SIZE_EXTRAP_RATIO), min(h0 * (1 + SIZE_EXTRAP_RATIO), h))
        return [cx - w * 0.5, cy - h * 0.5, max(w, 1.0), max(h, 1.0)]

    # ---------- 检测更新 ----------
    # 逐轴常速度卡尔曼滤波：既压住原生检测框的逐帧抖动，又不产生 EMA 式固定滞后，
    # 加减速由速度状态在几帧内跟上，外推直接用滤波后的速度。
    def update_det(self, det_bbox, ts: float) -> bool:
        """用新检测更新框与速度：卡尔曼平滑中心/宽高并估计速度。

        返回 False 表示本次检测被门控判为离群/串号框，未更新滤波（调用方
        不能拿它续命轨迹，否则轨迹会被错误检测一路拖着走）。
        """
        self._pred_cache = None
        nw = max(float(det_bbox[2]), 1.0)
        nh = max(float(det_bbox[3]), 1.0)
        nx = float(det_bbox[0]) + nw * 0.5
        ny = float(det_bbox[1]) + nh * 0.5
        self._last_innov = None
        dt = ts - self._kf_t
        if dt > KF_MAX_DT:
            # 漏检太久后重新匹配：旧速度/旧尺寸历史已不可信，按新检测重置
            self._size_hist.clear()
            self._size_hist.append((nw, nh))
            self._kf_cx = AxisKF(nx, KF_Q_POS, KF_R_POS, KF_VEL_INIT)
            self._kf_cy = AxisKF(ny, KF_Q_POS, KF_R_POS, KF_VEL_INIT)
            self._kf_w = AxisKF(nw, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT)
            self._kf_h = AxisKF(nh, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT)
            self._kf_t = ts
        else:
            if dt > 0:
                self._kf_cx.predict(dt)
                self._kf_cy.predict(dt)
                self._kf_w.predict(dt)
                self._kf_h.predict(dt)
                self._kf_t = ts
            # 宽高中值滤波：检测器对小车/边缘目标偶尔给出尺寸突跳框，或两个尺寸假设
            # 来回跳；取最近 3 帧中值再进卡尔曼，既不被单帧离群值带偏，也不给交替
            # 抖动制造偏差（直接限幅会在持续交替抖动时产生固定偏移）
            self._size_hist.append((nw, nh))
            if len(self._size_hist) >= 2:
                ws_sorted = sorted(p[0] for p in self._size_hist)
                hs_sorted = sorted(p[1] for p in self._size_hist)
                nw = ws_sorted[len(ws_sorted) // 2] if len(ws_sorted) % 2 else \
                    0.5 * (ws_sorted[len(ws_sorted) // 2 - 1] + ws_sorted[len(ws_sorted) // 2])
                nh = hs_sorted[len(hs_sorted) // 2] if len(hs_sorted) % 2 else \
                    0.5 * (hs_sorted[len(hs_sorted) // 2 - 1] + hs_sorted[len(hs_sorted) // 2])
            # 偶发离群框（检测框整块跳到另一辆车/另一处）不参与更新，保持预测位置，
            # 并告知调用方按漏检处理，避免框瞬移或把别的车接进这条轨迹
            ex = nx - self._kf_cx.pos
            ey = ny - self._kf_cy.pos
            reach = max(nw, nh, self._kf_w.pos, self._kf_h.pos) * KF_GATE_RATIO
            if math.hypot(ex, ey) > reach:
                self.bbox = [self._kf_cx.pos - self._kf_w.pos * 0.5,
                             self._kf_cy.pos - self._kf_h.pos * 0.5,
                             max(self._kf_w.pos, 1.0), max(self._kf_h.pos, 1.0)]
                self.vel = [self._kf_cx.vel, self._kf_cy.vel]
                return False
            # 观测中心重更新（OC-SORT ORU 简化）：漏检 1 帧以上再匹配时，旧速度可能
            # 已因加减速/转弯失效；用「上次观测→本次观测」的位移重建状态与速度，
            # 避免预测旧速度把框拖偏（只在缺口超过约 1.8 个检测间隔且未超时触发）
            gap_obs = ts - self.detect_ts if self.detect_ts > 0 else 0.0
            if self.frames >= 2 and gap_obs > max(0.06, 1.8 * self.frame_dt) \
                    and gap_obs <= KF_MAX_DT:
                ox, oy, ow, oh = self.bbox
                ocx, ocy = ox + ow * 0.5, oy + oh * 0.5
                lim = SPEED_MAX * max(self.px_scale, 1.0)
                vx = max(-lim, min(lim, (nx - ocx) / gap_obs))
                vy = max(-lim, min(lim, (ny - ocy) / gap_obs))
                vw = max(-lim, min(lim, (nw - ow) / gap_obs))
                vh = max(-lim, min(lim, (nh - oh) / gap_obs))
                self._kf_cx = AxisKF(nx, KF_Q_POS, KF_R_POS, KF_VEL_INIT)
                self._kf_cy = AxisKF(ny, KF_Q_POS, KF_R_POS, KF_VEL_INIT)
                self._kf_w = AxisKF(nw, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT)
                self._kf_h = AxisKF(nh, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT)
                self._kf_cx.vel, self._kf_cy.vel = vx, vy
                self._kf_w.vel, self._kf_h.vel = vw, vh
                self._kf_t = ts
                self.vel = [vx, vy]
                self.vel_ts = ts
                self.bbox = [nx - nw * 0.5, ny - nh * 0.5, max(nw, 1.0), max(nh, 1.0)]
                return True
            # 自动校准质量采样：记录更新前的新息（观测-预测）与当前滤波速度，
            # 轨迹采样线程据此估计框相对目标的滞后/抖动
            self._last_innov = (ex, ey, self._kf_cx.vel, self._kf_cy.vel)
            self._kf_cx.update(nx)
            self._kf_cy.update(ny)
            self._kf_w.update(nw)
            self._kf_h.update(nh)
        vlim = SPEED_MAX * max(self.px_scale, 1.0)
        new_vel = [max(-vlim, min(vlim, self._kf_cx.vel)),
                   max(-vlim, min(vlim, self._kf_cy.vel))]
        self.vel = new_vel
        self.vel_ts = ts
        w = max(self._kf_w.pos, 1.0)
        h = max(self._kf_h.pos, 1.0)
        self.bbox = [self._kf_cx.pos - w * 0.5, self._kf_cy.pos - h * 0.5, w, h]
        return True

    def _extrap_cap(self, base: float) -> float:
        """外推时长上限：小框（远景目标）检测断档时少推或不推。

        远处小车的像素速度受检测噪声影响很大，断检后继续按旧值外推，框会悬在
        空处。按 1080p 归一化框宽分档收紧外推时长，大车保持调用方给的完整上限。
        """
        w_norm = self.bbox[2] / max(self.px_scale, 1e-6)
        cap = base
        if w_norm < EXTRAP_CAP_SMALL[0]:
            cap = EXTRAP_CAP_SMALL[1]
        elif w_norm < EXTRAP_CAP_MID[0]:
            cap = EXTRAP_CAP_MID[1]
        elif w_norm < EXTRAP_CAP_LARGE[0]:
            cap = EXTRAP_CAP_LARGE[1]
        return min(base, cap)

    def at(self, ts: float, max_extrap: float = EXTRAP_MAX_SEC) -> tuple[list[float], list | None, list | None]:
        """车辆框与车牌在时刻 ts 的位置（按中心速度外推）。

        返回 (bbox, plate_bbox, plate_quad)。车牌和车辆用同一个位移外推，
        画面里两者永远贴在一起；只把车牌按最后一次检测的姿态输出、由前端
        再平移的话，车辆一加速车牌就会离开车身。
        """
        x, y, w, h = self.bbox
        dx = dy = 0.0
        # 外推上限：轨迹已失活（超过 LOST_HIDE_SEC/max_lost 没检测到）就不再按速度推了，
        # 否则车早开走了框还沿着旧速度一路飞（实测出现 x=-3190 的框）。
        # 每次最多推 max_extrap：漏检期间速度沿用旧值，推久了框会跑到画面外。
        # 非车辆类（红绿灯/路牌/行人）大多是固定物或慢目标，误检时速度估计会冲到
        # 上千 px/s，一律不外推，只停在最后一次检测的位置。
        if ts > self.detect_ts and self.active and self.cls in VEHICLE_CLASSES:
            cap = self._extrap_cap(max_extrap)
            b = self.predict_bbox(min(ts, self.detect_ts + cap))
            dx, dy = b[0] - x, b[1] - y
            w, h = b[2], b[3]
        quad_rel = getattr(self, "plate_quad_rel", None)
        if quad_rel:
            quad = [[x + dx + u * w, y + dy + v * h] for u, v in quad_rel]
            plate_quad = [[round(p[0], 1), round(p[1], 1)] for p in quad]
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            plate_bbox = [round(min(xs), 1), round(min(ys), 1),
                          round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)]
        else:
            rel = getattr(self, "plate_rel", None)
            if rel:
                ru, rv, rw, rh = rel
                plate_bbox = [round(x + dx + ru * w, 1), round(y + dy + rv * h, 1),
                              round(rw * w, 1), round(rh * h, 1)]
            else:
                plate_bbox = None
            plate_quad = None
        return [round(x + dx, 1), round(y + dy, 1), round(w, 1), round(h, 1)], \
            plate_bbox, plate_quad

    def snapshot_at(self, ts: float, max_extrap: float = EXTRAP_MAX_SEC) -> tuple[list[float], list | None, list | None]:
        """按时刻 ts 外推车辆框（兼容旧调用，内部走 at()）。"""
        return self.at(ts, max_extrap)

    def to_dict(self, now: float, max_extrap: float = EXTRAP_MAX_SEC) -> dict:
        # 框和车牌都按「now 时刻」外推后的位置输出：车辆和车牌用同一次投影，
        # 前端不需要再自己按速度平移车牌，避免两边算法不一致导致车牌脱离车身。
        bbox, plate_bbox, plate_quad = self.at(now, max_extrap)
        bx, by, bw, bh = bbox
        out = {
            "id": self.id,
            "cls": self.cls,
            "label": self.label,
            "conf": self.conf,
            "bbox": [round(v, 1) for v in bbox],
            # 已经包含在 bbox 里，保留只为兼容旧前端；
            # 非车辆类不外推，速度也归零，避免前端按误检抖动再推一次
            "vel": [round(self.vel[0], 1), round(self.vel[1], 1)]
                   if self.cls in VEHICLE_CLASSES else [0.0, 0.0],
            # 真实检测时刻与“检测后经过的秒数”：前端按它隐藏已消失的目标，
            # 不能只靠 active，否则框会在车辆消失后还停在原地好几百毫秒
            "seen": round(self.detect_ts, 3),
            "age": round(max(0.0, now - self.detect_ts), 3),
            # 中心点必须与外推后的 bbox 同一套坐标：用未外推的 self.bbox 算，
            # 移动中的车卡片上的「中心」会比实际画出来的框偏移几十像素（上下/左右）
            "center": [round(bx + bw / 2, 1), round(by + bh / 2, 1)],
            "plate": self.plate,
            "plate_conf": self.plate_conf,
            "plate_bbox": plate_bbox,
            "plate_quad": plate_quad,
            "plate_img": bool(self.plate_jpeg),
            "first_seen": round(self.first_seen, 2),
            "last_seen": round(self.last_seen, 2),
            "duration": round(max(0.0, now - self.first_seen), 2),
            "frames": self.frames,
            "active": self.active,
        }
        # 雷达融合信息：按雷达速度外推到 now，与 bbox 同一时刻
        if self.radar_id is not None and self.radar_match_ts > 0 \
                and now - self.radar_match_ts <= 1.5:
            dt = max(0.0, min(0.5, now - self.radar_match_ts))
            rx = self.radar_x + self.radar_vx * dt
            ry = self.radar_y + self.radar_vy * dt
            out.update({
                "radar_id": self.radar_id,
                "radar_x": round(rx, 2),
                "radar_y": round(ry, 2),
                "radar_dist": round(math.hypot(rx, ry), 2),
                "radar_speed": round(self.radar_vx, 2),
                "radar_vx": round(self.radar_vx, 2),
                "radar_vy": round(self.radar_vy, 2),
                "radar_age": round(max(0.0, now - self.radar_seen_ts), 2),
            })
        # 画面反投影地面坐标（标定后可用）：3D 模拟据此把车辆放到真实车道上
        if self.ground_x is not None and self.ground_y is not None \
                and now - self.ground_ts <= 1.5:
            out["ground_x"] = round(self.ground_x, 2)
            out["ground_y"] = round(self.ground_y, 2)
        return out


class Tracker:
    # max_lost 决定“框还画不画”：丢失目标后框保留一段时间再隐藏，检测断档或
    # 短暂遮挡时不会闪没。原来 1.2 秒太短——车辆被护栏/前车挡住 1 秒多就会
    # 失活、ID 换新，车牌结果一起丢；4 秒足够熬过常见遮挡，又不会让死框久留。
    # 失活轨迹仍保留 STALE_SEC 秒用于重新匹配，不丢车牌缓存。
    def __init__(self, iou_thr: float = 0.3, max_lost: float = 4.0,
                 min_vehicle_w: float = 0.0, frame_size: tuple[float, float] | None = None):
        self.iou_thr = iou_thr
        self.max_lost = max_lost
        # 源分辨率 (w, h)：用于判断轨迹是否已驶出画面（出画即失活）
        self.frame_size = frame_size
        # ByteTrack 两段匹配阈值：高分/低分分界，以及低分框放宽后的 IoU 门槛
        self.high_thr = 0.45
        self.low_iou_thr = 0.15
        # 建轨门槛：刚出现的检测框要连续 CONFIRM_HITS 帧匹配上才算真目标。
        # 单帧误检（远景小目标、树影、反光）不再产生一闪而过的 ID，ID 数量
        # 会明显下降，车牌缓存也不会被噪声轨迹挤掉。
        self.confirm_hits = 3
        # 车辆最小宽度（源分辨率像素）：小于它的车不建轨，见 update()
        self.min_vehicle_w = min_vehicle_w
        self.tracks: dict[int, Track] = {}
        self._next_id = 1
        # 检测帧间隔 EMA：失活窗口按它自适应，60fps 与 15fps 都不会让幽灵框滞留
        self._frame_dt = 1.0 / 60.0
        self._last_ts = 0.0
        # 低频画面运动估计器（app.motion.MotionTracker），由中继管线注入；
        # 为 None 时退化为纯卡尔曼外推，不影响离线测试
        self.motion = None
        self.cam_vel = [0.0, 0.0]
        # 自动校准质量累计量（单调递增，由外部按差分取窗口指标）：
        #   lag_sum/lag_n     新息沿运动方向投影换算的滞后毫秒数
        #   jit_sum/jit_n     输出中心相对匀速外推的残差（1080p 像素）
        #   hide_n/new_n      已确认车辆被隐藏次数 / 新建确认车辆数
        self._q_lag_sum = 0.0
        self._q_lag_n = 0
        self._q_jit_sum = 0.0
        self._q_jit_n = 0
        self._q_hide_n = 0
        self._q_new_n = 0
        self._q_veh_n = 0

    def apply_kf_params(self) -> None:
        """把当前模块级 KF_Q_POS / KF_R_POS 同步到已有轨迹的滤波器。"""
        try:
            tracks = list(self.tracks.values())
        except Exception:
            tracks = []
        rpos = KF_R_POS * KF_R_POS
        for t in tracks:
            try:
                for axis in (t._kf_cx, t._kf_cy):
                    axis.q = KF_Q_POS
                    axis.r = rpos
                t._pred_cache = None
            except Exception:
                continue

    def quality_totals(self) -> dict:
        """返回单调累计的质量计数，供自动校准按窗口差分。"""
        return {
            "lag_sum": self._q_lag_sum, "lag_n": self._q_lag_n,
            "jit_sum": self._q_jit_sum, "jit_n": self._q_jit_n,
            "hide_n": self._q_hide_n, "new_n": self._q_new_n,
            "veh_n": self._q_veh_n,
        }

    def prefetch_flow(self, ts: float) -> None:
        """把当前活动/近期轨迹到 ts 的光流速度一次性批量算好并缓存。

        密集车流下外推推送每帧要问几十条轨迹，逐条做 LK 会重建图像金字塔，
        批量一次算完（结果存内存缓存），后续 predict_bbox 直接命中。
        """
        m = self.motion
        if not FLOW_ENABLED or m is None:
            return
        items = []
        for t in self.tracks.values():
            if t.cls not in VEHICLE_CLASSES:
                continue
            if not t.active and ts - t.detect_ts > 2.0:
                continue
            items.append((t.bbox, t.detect_ts))
        if items:
            m.prefetch(items, ts)

    def _collect_quality(self, track, ts: float) -> None:
        """记录一次检测更新的质量样本（滞后 / 输出抖动），开销按每条轨迹 O(1)。"""
        sc = max(float(getattr(track, "px_scale", 1.0) or 1.0), 1e-6)
        inn = getattr(track, "_last_innov", None)
        if inn is not None:
            ex, ey, vx, vy = inn
            sp = math.hypot(vx, vy)
            # 只统计在运动的目标：静止目标没有方向，投影没有意义
            if sp >= 60.0 * sc:
                lag_ms = (ex * vx + ey * vy) / max(sp * sp, 1e-6) * 1000.0
                if -200.0 <= lag_ms <= 200.0:
                    self._q_lag_sum += lag_ms
                    self._q_lag_n += 1
        bx, by, bw, bh = track.bbox
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        prev = getattr(track, "_q_prev", None)
        if prev is not None:
            pcx, pcy, pvx, pvy, pts = prev
            dt = ts - pts
            if 0.0 < dt <= 0.12:
                px = pcx + pvx * dt
                py = pcy + pvy * dt
                resid = math.hypot(cx - px, cy - py) / sc
                if resid <= 80.0:
                    self._q_jit_sum += resid
                    self._q_jit_n += 1
        track._q_prev = (cx, cy, track.vel[0], track.vel[1], ts)

    def _px_scale(self) -> float:
        """源分辨率相对 1080p 的缩放，用于把框宽/外推阈值换算到统一基准。"""
        if self.frame_size and self.frame_size[0] > 0:
            return float(self.frame_size[0]) / 1920.0
        return 1.0

    @staticmethod
    def _compatible(track, det) -> bool:
        # 车辆之间允许匹配，避免 car/truck 类别抖动产生重复轨迹
        return track.cls == det["cls"] or (
            track.cls in VEHICLE_CLASSES and det["cls"] in VEHICLE_CLASSES
        )

    @staticmethod
    def _is_duplicate(det, cls, bbox, iou_thr: float = 0.25,
                      contain_thr: float = 0.45) -> bool:
        """剩余检测框与已占用检测框是否指向同一目标（同类或同为车辆且高度重叠）。"""
        dcls = det.get("cls")
        same = dcls == cls
        both_vehicle = dcls in VEHICLE_CLASSES and cls in VEHICLE_CLASSES
        if not (same or both_vehicle):
            return False
        db = det.get("bbox") or [0, 0, 0, 0]
        if iou(db, bbox) >= iou_thr or containment(db, bbox) >= contain_thr:
            return True
        if both_vehicle:
            # 检测框抖动到旧框旁边时 IoU 会掉得很低，但中心仍在同一车身范围内；
            # 不按中心兜住的话同一辆车会趁抖动空档另建一条轨迹（一车多框）
            dx = (db[0] + db[2] * 0.5) - (bbox[0] + bbox[2] * 0.5)
            dy = (db[1] + db[3] * 0.5) - (bbox[1] + bbox[3] * 0.5)
            reach = 0.45 * max(db[2], db[3], bbox[2], bbox[3])
            return math.hypot(dx, dy) <= reach
        return False

    def _assign(self, tids, dets, ts: float, thr: float, by_distance: bool = False,
                max_gap: float = BY_DIST_MAX_GAP):
        """按预测位置给轨迹分配检测（贪心，按 IoU 从高到低或距离从近到远）。"""
        cands = []
        for tid in tids:
            track = self.tracks[tid]
            pred = track.predict_bbox(ts)
            for i, det in enumerate(dets):
                if not self._compatible(track, det):
                    continue
                if by_distance:
                    # IoU 接不上时（车开得快、检测跳帧或框抖动大）
                    # 退一步用中心距离：只要预测位置够近就认为是同一辆车，
                    # 否则轨迹会被拆成新 ID，车牌结果一起丢失。
                    # 门限随「多久没匹配上」放宽：小目标（宽 40px）以 600px/s
                    # 横穿时，一帧就走出半个车身，固定 0.7 倍宽度接不上。
                    dcx = det["bbox"][0] + det["bbox"][2] * 0.5 - (pred[0] + pred[2] * 0.5)
                    dcy = det["bbox"][1] + det["bbox"][3] * 0.5 - (pred[1] + pred[3] * 0.5)
                    gap = max(0.0, ts - track.detect_ts)
                    if gap > max_gap:
                        continue
                    grow = 1.0 + min(gap, 0.25) * 2.0
                    # 0.45 倍框尺寸：够接住漏检一两帧/快车的小偏差，又不会把
                    # 旁边的车（中心差近一个车身）接成同一条轨迹导致框瞬移到别的车上；
                    # 框尺寸差一倍以上也直接拒绝（远近不同的车串号）
                    dw, dh = det["bbox"][2], det["bbox"][3]
                    if min(pred[2], dw) / max(pred[2], dw, 1.0) < 0.5 \
                            or min(pred[3], dh) / max(pred[3], dh, 1.0) < 0.5:
                        continue
                    reach_x = max(pred[2], dw) * 0.45 * grow
                    reach_y = max(pred[3], dh) * 0.45 * grow
                    if abs(dcx) > reach_x or abs(dcy) > reach_y:
                        continue
                    cands.append(((dcx / reach_x) ** 2 + (dcy / reach_y) ** 2, tid, i))
                else:
                    score = iou(pred, det["bbox"])
                    if score >= thr:
                        cands.append((-score, tid, i))
        cands.sort(key=lambda c: c[0])
        used = set()
        taken_det = set()
        pairs = []
        for _, tid, i in cands:
            if tid in used or i in taken_det:
                continue
            used.add(tid)
            taken_det.add(i)
            pairs.append((tid, dets[i]))
        return pairs, used, taken_det

    def update(self, detections: list[dict], now: float, ts: float | None = None) -> list[Track]:
        ts = now if ts is None else ts
        motion = self.motion
        if motion is not None:
            try:
                self.cam_vel = motion.get_cam_vel()
            except Exception:
                pass
        cam_now = self.cam_vel
        for _t in self.tracks.values():
            _t._motion = motion
            _t._cam_now = cam_now
        # 匹配阶段每条轨迹都会按 ts 预测位置；先把光流批量算好，避免逐条重建金字塔
        if FLOW_ENABLED and motion is not None:
            try:
                self.prefetch_flow(ts)
            except Exception:
                pass
        if self._last_ts > 0:
            fdt = ts - self._last_ts
            if 0.0 < fdt < 0.5:
                self._frame_dt = self._frame_dt * 0.8 + fdt * 0.2
        self._last_ts = ts
        # 小目标过滤：远景里十几像素宽的车（车位、交通灯、反光）几乎每帧都换 ID，
        # 是「ID 每 6 秒全部换新」「框凝固不动」的主要噪声来源。这类目标即使
        # 检测到也读不出车牌，直接不建轨。阈值按 1080p 校准，高分辨率按宽度比例放大。
        min_w = self.min_vehicle_w
        if min_w > 0:
            # 远景检测（source="far"，ROI 高分辨率裁图）的小框更可信，不吃建轨最小宽度限制，
            # 否则远处小车（ROI 内 24~40px）在换算到显示坐标后会被这里直接过滤掉
            detections = [
                d for d in detections
                if d.get("cls") not in VEHICLE_CLASSES or d["bbox"][2] >= min_w
                or d.get("source") == "far"
            ]
        # ByteTrack 两段匹配：先用高分框匹配，剩下的轨迹再用低分框找回。
        # 车辆被护栏/前车短暂遮挡时框会掉到低分区，直接丢弃会让 ID 断开、
        # 车牌框频繁消失——把低分框也参与匹配是这一步的关键收益。
        high = [d for d in detections if float(d.get("conf") or 0.0) >= self.high_thr]
        low = [d for d in detections if float(d.get("conf") or 0.0) < self.high_thr]
        det_pairs = []

        active_ids = [tid for tid, t in self.tracks.items() if t.active]
        # 失活轨迹参与重新匹配只保留最近 2 秒内丢失的、且最多 LOST_MATCH_MAX 条：
        # 密集车流 12 秒保留期内会堆积上百条旧轨迹，全量参与匹配会把跟踪拖慢十倍
        lost_ids = [(t.detect_ts, tid) for tid, t in self.tracks.items()
                    if not t.active and ts - t.detect_ts <= 2.0]
        if len(lost_ids) > LOST_MATCH_MAX:
            lost_ids.sort(reverse=True)
            lost_ids = lost_ids[:LOST_MATCH_MAX]
        lost_ids = [tid for _, tid in lost_ids]

        # 1) 活跃轨迹 + 高分检测：IoU
        pairs, used_t, used_d = self._assign(active_ids, high, ts, self.iou_thr)
        # 2) 活跃轨迹 + 高分检测：IoU 接不上时按中心距离兜底
        rest_t = [tid for tid in active_ids if tid not in used_t]
        rest_d = [i for i in range(len(high)) if i not in used_d]
        pairs2, used_t2, used_d2 = self._assign(
            rest_t, [high[i] for i in rest_d], ts, 0.0, by_distance=True
        )
        for tid, det in pairs2:
            used_t.add(tid)
            pairs.append((tid, det))
        used_d.update(rest_d[i] for i in used_d2)
        det_pairs.extend(pairs)

        # 3) 剩余活跃轨迹 + 低分检测：IoU 阈值放宽（低分框本来就不准）
        rest_t = [tid for tid in active_ids if tid not in used_t]
        pairs3, used_t3, _ = self._assign(rest_t, low, ts, self.low_iou_thr)
        used_t.update(used_t3)
        det_pairs.extend(pairs3)

        # 4) 失活轨迹 + 剩余检测：找回被短暂遮挡/漏检的车，延续原来的车牌
        #    先剔除与已匹配检测框高度重叠的剩余框：检测器（NMS 阈值偏松）会为同
        #    一辆车多输出一个位置略偏的框，若拿它去匹配失活轨迹或新建轨迹，画面里
        #    同一辆车就会出现多个框、多个 ID。
        occupied = [(det["cls"], list(det["bbox"])) for _, det in det_pairs]
        rest_d = [d for i, d in enumerate(high)
                  if i not in used_d
                  and not any(self._is_duplicate(d, cls, bbox) for cls, bbox in occupied)]
        rest_t = [tid for tid in lost_ids if tid not in used_t]
        if rest_t and rest_d:
            pairs4, used_t4, used_d4 = self._assign(rest_t, rest_d, ts, self.iou_thr)
            used_t.update(used_t4)
            det_pairs.extend(pairs4)
            # 4b) 失活轨迹 + IoU 没接上的剩余高分框：按卡尔曼预测中心距离找回
            #     （短暂遮挡后位置有偏移、框也抖，IoU 可能掉到阈值下，但预测位置仍然接近）
            rest_t = [tid for tid in rest_t if tid not in used_t4]
            rest_d2 = [d for i, d in enumerate(rest_d) if i not in used_d4]
            if rest_t and rest_d2:
                pairs4b, used_t4b, _ = self._assign(
                    rest_t, rest_d2, ts, 0.0, by_distance=True, max_gap=LOST_DIST_MAX_GAP
                )
                used_t.update(used_t4b)
                det_pairs.extend(pairs4b)

        # 5) 没匹配上的检测：新建轨迹。低分框（< high_thr）只用于延续已有轨迹、
        #    不用于新建（ByteTrack 约定），否则残留的低分重复框会不断派生新轨迹。
        matched_det_ids = {id(det) for _, det in det_pairs}
        occupied = [(det["cls"], list(det["bbox"])) for _, det in det_pairs]
        # 现有活动轨迹的预测框也参与查重：模型对同一辆车的框上下/大小抖动时，新框
        # 可能某帧与旧轨迹预测框 IoU 不够而另建新轨，导致同一辆车短暂出现两个框
        active_boxes = [(t.cls, t.predict_bbox(ts)) for t in self.tracks.values() if t.active]
        leftovers = [det for det in detections
                     if id(det) not in matched_det_ids
                     and float(det.get("conf") or 0.0) >= self.high_thr]
        leftovers.sort(key=lambda d: -float(d.get("conf") or 0.0))
        for det in leftovers:
            if any(self._is_duplicate(det, cls, bbox)
                   for cls, bbox in occupied + active_boxes):
                continue
            track = Track(self._next_id, det, now)
            track.px_scale = self._px_scale()
            track.frame_dt = self._frame_dt
            track.detect_ts = ts
            track.first_detect_ts = ts
            track.vel_ts = ts
            track._kf_t = ts
            track._motion = motion
            track._cam_now = cam_now
            track._cam_at_det = list(cam_now)
            # 首帧就当作 1 次命中，连续匹配到 confirm_hits 帧才向外部“报到”
            track.confirmed = self.confirm_hits <= 1
            self.tracks[self._next_id] = track
            self._next_id += 1
            occupied.append((det["cls"], list(det["bbox"])))

        accepted_pairs = []
        for tid, det in det_pairs:
            track = self.tracks[tid]
            track._motion = motion
            track._cam_now = cam_now
            track.frame_dt = self._frame_dt
            # 两帧中心差分求速度（EMA 平滑），框跟随本次检测；离群检测不续命
            if not track.update_det(det["bbox"], ts):
                continue
            try:
                self._collect_quality(track, ts)
                if track.cls in VEHICLE_CLASSES:
                    self._q_veh_n += 1
            except Exception:
                pass
            track._cam_at_det = list(cam_now)
            accepted_pairs.append((tid, det))
            # 检测框对应的码流时刻：匹配、外推、前端对齐全部以它为准
            track.detect_ts = ts
            # 车牌框按相对位置随车辆框同步移动，避免车走了框还停在识别时的位置
            project_plate(track)
            track.conf = det["conf"]
            # 车辆类别做多帧投票，抑制 YOLO 把卡车/货车在 bus/truck/car 之间来回抖：
            # 只有新类别累计票数超过当前类别才切换标签，避免单帧误判改标签。
            cls = det.get("cls")
            if cls:
                # 车辆间的 COCO 检测做多帧投票；首帧票已在 Track.__init__ 写入，跳过本帧
                if (det.get("source") == "coco" and cls in VEHICLE_CLASSES
                        and track.cls in VEHICLE_CLASSES):
                    if track.frames > 1:
                        for c in list(track._cls_votes):
                            track._cls_votes[c] *= 0.9
                            if track._cls_votes[c] < 0.05:
                                del track._cls_votes[c]
                        track._cls_votes[cls] = track._cls_votes.get(cls, 0.0) + 1.0
                        best = max(track._cls_votes, key=lambda c: track._cls_votes[c])
                        if best != track.cls:
                            track.cls = best
                            track.label = CN_NAMES.get(best, det.get("label") or best)
                else:
                    track.cls = cls
                    track.label = det["label"]
            track.last_seen = now
            track.hits += 1
            track.frames += 1
            track.active = True
            # 命中数够且跨过最短时长才确认，2~3 帧的误检闪框不会出现在画面上；
            # 红绿灯/路牌等固定物要求更久，云朵/护栏的偶发误检不会闪出来
            min_span = CONFIRM_MIN_SPAN if track.cls in VEHICLE_CLASSES \
                else CONFIRM_SIGN_MIN_SPAN
            was_confirmed = track.confirmed
            if track.hits >= self.confirm_hits \
                    and ts - track.first_detect_ts >= min_span:
                track.confirmed = True
                if not was_confirmed and track.cls in VEHICLE_CLASSES:
                    self._q_new_n += 1
        # 被门控拒绝的离群检测不算匹配：轨迹按漏检处理（超时失活），不续命
        det_pairs = accepted_pairs

        # 同一目标只保留一条轨迹：新确认轨迹与更早的已确认活动轨迹高度重叠时丢弃
        # 后者（保留 id 更小/更早建立的），避免同一辆车套两个框、两个 ID 来回跳
        confirmed = sorted((t for t in self.tracks.values() if t.confirmed and t.active),
                           key=lambda t: t.id)
        for i, t in enumerate(confirmed):
            dup = None
            for o in confirmed[:i]:
                if o.active and self._is_duplicate({"cls": t.cls, "bbox": t.bbox}, o.cls, o.bbox):
                    dup = o
                    break
            if dup is not None:
                # 保留更早的轨迹，把新轨迹已读出的车牌与相对位置并过去，
                # 再把重复轨迹失活，画面里同一目标始终只有一个框、一个车牌框
                if t.plate and not dup.plate:
                    dup.plate, dup.plate_conf, dup.plate_valid = t.plate, t.plate_conf, t.plate_valid
                    dup.plate_jpeg = t.plate_jpeg
                    dup.plate_votes = list(t.plate_votes or [])
                if (t.plate_quad_rel or t.plate_rel) and not (dup.plate_quad_rel or dup.plate_rel):
                    dup.plate_quad_rel = t.plate_quad_rel
                    dup.plate_rel = t.plate_rel
                    dup.plate_quad_rel_target = t.plate_quad_rel_target
                    dup.plate_rel_target = t.plate_rel_target
                    dup.plate_rel_t = t.plate_rel_t
                    dup.plate_ref_w = t.plate_ref_w
                    dup.plate_ref_h = t.plate_ref_h
                    dup.plate_bbox = t.plate_bbox
                    dup.plate_quad = t.plate_quad
                    project_plate(dup)
                t.active = False

        # 失活判定必须覆盖所有轨迹（含本帧新建的）：新建轨迹这帧虽未匹配到，
        # 但 detect_ts = ts，不会误判。用码流时间戳 ts 而非墙钟 now 判断，
        # 与 kf/外推同一基准；极端情况下（ts 停住）再用墙钟兜底。
        matched_tids = {tid for tid, _ in det_pairs}
        for tid, track in self.tracks.items():
            if tid in matched_tids:
                continue
            track.frames += 1
            # 失活有两个来源：
            # 1) 超过 max_lost 没检测到（长时间遮挡/消失）；
            # 2) 超过 LOST_HIDE_SEC 还没再检测到（短暂漏检后丢了）。车辆 1.2 秒在
            #    画面里能开出几百像素，继续按旧速度外推只会得到画面外的幽灵框
            #    （实测 traffic light/车被推到 x=-1222、x=3988）。失活后轨迹仍保留
            #    STALE_SEC 供重新匹配找回车牌，只是不再当活动目标推送/外推。
            #    用码流时间戳 ts（不是墙钟 now）判断，和 kf/外推同一基准。
            #    远景小框（宽 < 120，1080p 基准）漏检概率高、估的速度也不准，残留框
            #    更扎眼，失活时间收紧到 LOST_HIDE_SMALL_SEC。
            if track.cls in VEHICLE_CLASSES:
                hide_sec = max(LOST_HIDE_SEC, LOST_HIDE_FRAMES * self._frame_dt)
                w_norm = track.bbox[2] / max(track.px_scale, 1e-6)
                if w_norm < 120.0:
                    hide_sec = max(LOST_HIDE_SMALL_SEC, LOST_HIDE_SMALL_FRAMES * self._frame_dt)
            else:
                hide_sec = NONVEH_HIDE_SEC
            if ts - track.detect_ts > hide_sec or now - track.last_seen > self.max_lost:
                if track.active and track.confirmed and track.cls in VEHICLE_CLASSES:
                    self._q_hide_n += 1
                track.active = False

        # 出画失活：最近检测到的中心已经靠近/越过画面边界，且速度指向画外，
        # 说明目标正在驶离画面。1.2s 的 LOST_HIDE_SEC 对它太长——这段时间里
        # 即使只外推 0.25s 也会把框推到画面外（实测 id14 car: x 3.4 → -302.8）。
        # 用最近一次检测的 bbox + vel 判断方向，出画即失活，不再推送/外推。
        cw = self.frame_size[0] if self.frame_size else 0.0
        ch = self.frame_size[1] if self.frame_size else 0.0
        if cw > 0 and ch > 0:
            for tid, track in self.tracks.items():
                if not track.active or tid in matched_tids:
                    continue
                bx, by, bw, bh = track.bbox
                cx, cy = bx + bw * 0.5, by + bh * 0.5
                # 出画位移也按框尺寸限幅：噪声速度（±上千 px/s）乘 0.25s 会把画面内
                # 上方/边缘的正常目标误判成「已出画」，框突然消失像在乱跳
                vx = max(-bw * EXTRAP_EXIT_RATIO,
                         min(bw * EXTRAP_EXIT_RATIO, track.vel[0] * EXTRAP_MAX_SEC))
                vy = max(-bh * EXTRAP_EXIT_RATIO,
                         min(bh * EXTRAP_EXIT_RATIO, track.vel[1] * EXTRAP_MAX_SEC))
                if (cx < 0 or cx > cw or cy < 0 or cy > ch
                        or cx + vx < -bw * 0.25 or cx + vx > cw + bw * 0.25
                        or cy + vy < -bh * 0.25 or cy + vy > ch + bh * 0.25):
                    track.active = False

        # 失活轨迹不能一直留着：tracks 无限增长会让每帧匹配退化成 O(历史轨迹数)，
        # 长时间运行后检测帧率被拖垮（表现为框越来越跟不上画面）。
        stale = [tid for tid, t in self.tracks.items()
                 if not t.active and (ts - t.detect_ts > STALE_SEC
                                      or now - t.last_seen > STALE_SEC)]
        for tid in stale:
            del self.tracks[tid]

        return [t for t in self.tracks.values() if t.active]

    def vehicles_needing_ocr(self, max_attempts: int = 8, min_good_conf: float = 0.6) -> list[Track]:
        """待 OCR 的车辆：框大的（离得近）优先，车牌才可能有足够像素。

        已读出车牌但格式不合法或置信度偏低的轨迹继续尝试，后续更清晰的
        帧用更高置信度的结果覆盖（不做多帧投票）。
        """
        items = []
        for t in self.tracks.values():
            if not (t.active and t.confirmed and t.cls in VEHICLE_CLASSES):
                continue
            # 文字还没读好，或者车身框尺寸变化较大（车牌位置可能已漂移）
            need_text = (t.ocr_attempts < max_attempts
                         and (not t.plate or not t.plate_valid or t.plate_conf < min_good_conf))
            if need_text or plate_stale(t):
                items.append(t)
        items.sort(key=lambda t: -(t.bbox[2] * t.bbox[3]))
        return items
