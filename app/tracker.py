# -*- coding: utf-8 -*-
"""轻量 IoU 跟踪器：给目标分配稳定 ID，并缓存车牌结果避免重复 OCR。"""
from __future__ import annotations

import math
from collections import deque

from .detector import CN_NAMES

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}
STALE_SEC = 12.0  # 失活轨迹保留时长：够画面里短暂遮挡后重连，又不至于无限堆积
EXTRAP_MAX_SEC = 0.25  # 单次快照最多外推多久：漏检期间速度沿用旧值，推太久框会飞
LOST_HIDE_SEC = 0.6  # 超过多久没被检测到就判定「出画/消失」，不再当作活动目标推送
SPEED_MAX = 1800.0  # 速度估计上限（px/s，1080p 基准）：超过视为误检抖动
# 速度用 ~0.2s 窗口内的位移均值估计：60fps 下逐帧差分会把模型几像素的框抖动
# 放大成上千 px/s（实测 vel 在 ±1800 之间来回翻），外推后画面里的框不停乱跳。
VEL_WINDOW = 0.18
VEL_MIN_SPAN = 0.06   # 窗口内至少积累该时长才估速度，避免只隔 1~2 帧就估速
VEL_MAX_GAP = 0.25    # 距上次检测超过该时长（漏检/重配）重新累积，不沿用旧速度
VEL_EMA_K = 0.32      # 速度 EMA 增益：压低单次检测跳变对速度的冲击
EXTRAP_POS_RATIO = 0.25  # 失活/漏检轨迹的外推位移不超过框宽/高的该比例，避免旧速度把框甩飞
FRESH_AGE_SEC = 0.15  # 距上次检测在该时长内视为正常检测延迟（不按小目标档位截断外推）
# 中心距离兜底匹配只用于刚漏检一两帧的情况：隔了很久（>0.15s，约 9 帧）还按距离
# 硬接会把旧轨迹接到另一辆车上，框从一处「瞬移」到另一处，看起来就是乱跳。
BY_DIST_MAX_GAP = 0.15
# 小目标（远景小车）漏检后不沿用旧速度长推：像素速度本来就不准，推久了框
# 会悬在空处。按 1080p 归一化框宽分档给外推上限（秒），超过就停在最后检测位置。
EXTRAP_CAP_SMALL = (90.0, 0.04)
EXTRAP_CAP_MID = (160.0, 0.06)
EXTRAP_CAP_LARGE = (260.0, 0.08)
EXTRAP_CAP_BIG = 0.10  # 大目标（近处大车）外推上限
LOST_HIDE_SMALL_SEC = 0.35  # 小目标（远景/小框）多久没检测到就失活，不保留残留框
# 平滑系数：模型对大目标/遮挡目标的框常逐帧在两三个假设间跳（宽高差 20~30%），
# 中心/宽高用更强的 EMA 平滑，滞后由按速度外推补回，画面上的框不再抖。
CENTER_EMA = 0.20        # 已确认轨迹中心 EMA（原 0.55）
CENTER_EMA_FIRST = 0.60  # 刚建轨前两帧快速锁定
SIZE_EMA = 0.16          # 已确认轨迹宽/高 EMA（原 0.35）
SIZE_EMA_FIRST = 0.60
# 极端跳变限幅（围绕预测位置，阈值远高于正常抖动，不产生零均值抖动的静区偏移）：
# 单帧中心偏差超过框尺寸 × max(50%, 6.0×帧间隔秒)、宽高变化超过 × max(30%, 3.0×间隔)
# 才截断，防止检测框偶发整块跳到另一处时画面上的框瞬移；阈值留足余量，避免
# 加速/快速目标因残差偏大被限幅后越跟越滞后。
JUMP_CENTER_MIN = 0.50
JUMP_CENTER_PER_SEC = 6.0
JUMP_CENTER_MAX = 0.60
JUMP_SIZE_MIN = 0.30
JUMP_SIZE_PER_SEC = 3.0
JUMP_SIZE_MAX = 0.60
# 速度变化限幅：每次更新速度最多变化 框尺寸 × 6/s² × 帧间隔，避免单帧检测抖动把
# 速度翻成 ±上千 px/s，外推后框来回甩。
VEL_ACCEL_MAX = 6.0
VEL_ACCEL_MIN_DT = 0.016
CONFIRM_MIN_SPAN = 0.08  # 车辆建轨确认至少跨过的时长（秒），过滤 2~3 帧就消失的误检闪框
CONFIRM_SIGN_MIN_SPAN = 0.22  # 红绿灯/路牌等非车辆类别需要更久的连续命中才算真目标
NONVEH_HIDE_SEC = 0.30  # 非车辆目标丢失后保留时长：云朵/护栏偶发误检不长时间挂在天空
MEDIAN_LEN = 3  # 原始检测框先做 3 帧中值滤波，剔掉单帧跳到另一套框的离群值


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


# 车辆框相对上次定位车牌时的宽度变化超过这个比例，就重新定位一次车牌：
# 车辆驶近/驶远时视角会从正后方变成斜后方，车牌在车身框里的相对位置会变，
# 一直用旧的归一化位置会让黄框飘到车顶/车尾外。
PLATE_STALE_RATIO = 0.2


def plate_stale(track) -> bool:
    """判断车牌位置是否因车辆框缩放而漂移，需要重新定位。"""
    ref_w = getattr(track, "plate_ref_w", 0.0)
    if ref_w <= 0 or not (getattr(track, "plate_bbox", None) or getattr(track, "plate_quad_rel", None)):
        return False
    return abs(track.bbox[2] - ref_w) / ref_w > PLATE_STALE_RATIO


def project_plate(track) -> None:
    """把缓存的车牌位置按当前车辆框重新投影。

    车牌位置存的是相对车辆框的归一化坐标（0~1 的 u/v 比例），
    车辆靠近/远离时检测框会变大变小，车牌在车身上的相对位置不变、
    尺寸跟着放大缩小；如果只按左上角平移，车一开近车牌框就落到车身外面。
    """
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
        self.plate_jpeg = None
        # 定位到当前车牌位置时的车辆框宽度：车身缩放超过 PLATE_STALE_RATIO
        # 后需要重新定位车牌，避免归一化位置随视角变化越飘越远
        self.plate_ref_w = 0.0
        self.ocr_attempts = 0
        self.ocr_last = 0.0
        self.active = True
        # 是否已过建轨确认（连续命中 confirm_hits 帧），未确认的轨迹不对外输出
        self.confirmed = False
        # 目标中心速度（像素/秒）：短窗口位移均值 + EMA 平滑，供匹配与外推使用
        self.vel = [0.0, 0.0]
        self.vel_ts = now
        # (ts, cx, cy) 位置历史，用于在 ~0.2s 窗口上估计速度，抑制逐帧框抖动
        self._vel_hist: deque[tuple[float, float, float]] = deque()
        # (ts, cx, cy, w, h) 原始检测历史，用于 3 帧中值滤波剔除单帧离群框
        self._det_hist: deque[tuple[float, float, float, float, float]] = deque()
        # 中心 EMA 平滑造成的固定时间滞后（秒）：外推/匹配时补回去，框既不抖也不落后
        self._lag_sec = 0.0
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

    def predict_bbox(self, ts: float) -> list[float]:
        # 平滑后的 bbox 相对真实位置固定滞后 _lag_sec（EMA 的相位延迟），
        # 外推/匹配时把这段补回去，否则车越快框越落后，且匹配 IoU 变差
        dt = ts - self.detect_ts + self._lag_sec
        if dt <= 0 or (self.vel[0] == 0.0 and self.vel[1] == 0.0):
            return self.bbox
        dt = min(dt, 1.2)  # 轨迹丢失后限制外推时长，避免框飞走
        return [
            self.bbox[0] + self.vel[0] * dt,
            self.bbox[1] + self.vel[1] * dt,
            self.bbox[2],
            self.bbox[3],
        ]

    # ---------- 检测更新（无卡尔曼） ----------
    # 最初版本的跟踪算法：框直接跟随检测；中心速度用相邻两次检测的中心差分，
    # 再做一阶 EMA 平滑；外推时尺寸不变，只按速度平移 bbox 左上角。
    def update_det(self, det_bbox, ts: float) -> None:
        """用新检测更新框与速度：中值滤波 + 强 EMA 平滑 + 速度限幅，抑制框抖动。"""
        old = self.bbox
        ow, oh = max(old[2], 1.0), max(old[3], 1.0)
        ocx, ocy = old[0] + old[2] * 0.5, old[1] + old[3] * 0.5
        nx, ny = det_bbox[0] + det_bbox[2] * 0.5, det_bbox[1] + det_bbox[3] * 0.5
        nw, nh = max(det_bbox[2], 1.0), max(det_bbox[3], 1.0)
        # 3 帧中值滤波：模型偶尔单帧跳到另一套框（中心/宽高突变），中值直接把它剔掉
        self._det_hist.append((ts, nx, ny, nw, nh))
        while len(self._det_hist) > MEDIAN_LEN:
            self._det_hist.popleft()
        if len(self._det_hist) >= MEDIAN_LEN:
            nx = sorted(v[1] for v in self._det_hist)[MEDIAN_LEN // 2]
            ny = sorted(v[2] for v in self._det_hist)[MEDIAN_LEN // 2]
            nw = sorted(v[3] for v in self._det_hist)[MEDIAN_LEN // 2]
            nh = sorted(v[4] for v in self._det_hist)[MEDIAN_LEN // 2]
        dt = ts - self.vel_ts
        first = self.hits <= 2
        if not first and dt > 0:
            # 极端跳变限幅：围绕预测位置截断，阈值远大于正常抖动，不影响零均值噪声
            dt_eff = max(VEL_ACCEL_MIN_DT, min(dt, VEL_MAX_GAP))
            px_ = ocx + self.vel[0] * dt_eff
            py_ = ocy + self.vel[1] * dt_eff
            max_move = max(ow, oh) * max(JUMP_CENTER_MIN,
                                         min(JUMP_CENTER_MAX, JUMP_CENTER_PER_SEC * dt_eff))
            dx, dy = nx - px_, ny - py_
            step = math.hypot(dx, dy)
            if step > max_move:
                k = max_move / step
                nx, ny = px_ + dx * k, py_ + dy * k
            max_dw = ow * max(JUMP_SIZE_MIN,
                              min(JUMP_SIZE_MAX, JUMP_SIZE_PER_SEC * dt_eff))
            max_dh = oh * max(JUMP_SIZE_MIN,
                              min(JUMP_SIZE_MAX, JUMP_SIZE_PER_SEC * dt_eff))
            nw = ow + max(-max_dw, min(max_dw, nw - ow))
            nh = oh + max(-max_dh, min(max_dh, nh - oh))
        # 中心/宽高 EMA：平滑前后的延迟由按速度外推补偿，视觉上既不抖也不落后
        a = SIZE_EMA_FIRST if first else SIZE_EMA
        w = ow * (1 - a) + nw * a
        h = oh * (1 - a) + nh * a
        ac = CENTER_EMA_FIRST if first else CENTER_EMA
        cx = ocx * (1 - ac) + nx * ac
        cy = ocy * (1 - ac) + ny * ac
        self.bbox = [cx - w * 0.5, cy - h * 0.5, max(w, 1.0), max(h, 1.0)]
        # 平滑滞后时间：3 帧中值滤波约滞后 1 帧，加上 EMA 相位滞后 dt×(1-ac)/ac，
        # 外推/匹配时按速度补回，否则车越快框越落后
        if 0 < dt < VEL_MAX_GAP:
            median_lag = dt * (MEDIAN_LEN - 1) / 2.0
            self._lag_sec = min(0.15, median_lag + dt * (1.0 - ac) / ac)
        else:
            self._lag_sec = 0.0
        # 速度用平滑后中心的窗口位移估计（原始检测抖动已先滤掉一层），再做 EMA 与
        # 加速度限幅，避免单帧框抖动把速度翻成 ±上千 px/s，外推后框来回甩
        if dt > 1e-4:
            if dt > VEL_MAX_GAP:
                # 漏检/重新匹配后隔了很久：旧速度已不可信，清空窗口重新累积
                self._vel_hist.clear()
                self.vel = [0.0, 0.0]
            else:
                self._vel_hist.append((ts, cx, cy))
                while self._vel_hist and ts - self._vel_hist[0][0] > VEL_WINDOW:
                    self._vel_hist.popleft()
                if len(self._vel_hist) >= 2:
                    t0, x0, y0 = self._vel_hist[0]
                    span = ts - t0
                    if span >= VEL_MIN_SPAN:
                        vlim = SPEED_MAX * max(self.px_scale, 1.0)
                        vx = max(-vlim, min(vlim, (cx - x0) / span))
                        vy = max(-vlim, min(vlim, (cy - y0) / span))
                        k = 0.5 if first else VEL_EMA_K
                        nvx = self.vel[0] * (1 - k) + vx * k
                        nvy = self.vel[1] * (1 - k) + vy * k
                        if not first:
                            dt_eff = max(VEL_ACCEL_MIN_DT, min(dt, VEL_MAX_GAP))
                            max_dv = max(w, h) * VEL_ACCEL_MAX * dt_eff
                            nvx = self.vel[0] + max(-max_dv, min(max_dv, nvx - self.vel[0]))
                            nvy = self.vel[1] + max(-max_dv, min(max_dv, nvy - self.vel[1]))
                        self.vel = [nvx, nvy]
            self.vel_ts = ts

    def _extrap_cap(self, base: float) -> float:
        """外推时长上限：按 1080p 归一化框宽分档，整体收紧。

        检测帧率已到 60fps，检测帧与播放时刻只差几十毫秒；漏检/重配的轨迹如果
        按旧速度长推，几十像素的框抖动会被放大成几百像素的漂移，表现为框乱跳。
        """
        w_norm = self.bbox[2] / max(self.px_scale, 1e-6)
        if w_norm < EXTRAP_CAP_SMALL[0]:
            cap = EXTRAP_CAP_SMALL[1]
        elif w_norm < EXTRAP_CAP_MID[0]:
            cap = EXTRAP_CAP_MID[1]
        elif w_norm < EXTRAP_CAP_LARGE[0]:
            cap = EXTRAP_CAP_LARGE[1]
        else:
            cap = EXTRAP_CAP_BIG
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
        age = max(0.0, ts - self.detect_ts)
        if self.active and self.cls in VEHICLE_CLASSES \
                and (age > 0 or self._lag_sec > 0):
            # 连续检测中的延迟（推理管线 1~5 帧 + 漏 1~2 帧）通常有 40~150ms：
            # 小目标档位（0.04~0.10s）只用于久未检测到的旧轨迹，正常跟踪时按完整
            # 延迟外推，否则快速运动的小车框会明显跟不上目标
            cap = max_extrap if age <= FRESH_AGE_SEC else self._extrap_cap(max_extrap)
            b = self.predict_bbox(self.detect_ts + min(age, cap))
            dx, dy = b[0] - x, b[1] - y
            if age > FRESH_AGE_SEC:
                # 旧轨迹的速度可能已过时：位移再按框自身尺寸兜底，避免甩飞
                max_dx, max_dy = w * EXTRAP_POS_RATIO, h * EXTRAP_POS_RATIO
                dx = max(-max_dx, min(max_dx, dx))
                dy = max(-max_dy, min(max_dy, dy))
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
        return iou(db, bbox) >= iou_thr or containment(db, bbox) >= contain_thr

    def _assign(self, tids, dets, ts: float, thr: float, by_distance: bool = False):
        """按预测位置给轨迹分配检测（贪心，按 IoU 从高到低或距离从近到远）。"""
        cands = []
        for tid in tids:
            track = self.tracks[tid]
            pred = track.predict_bbox(ts)
            for i, det in enumerate(dets):
                if not self._compatible(track, det):
                    continue
                if by_distance:
                    # IoU 接不上时（车开得快、检测跳帧，两帧位移超过半个车身）
                    # 退一步用中心距离：只要预测位置够近就认为是同一辆车，
                    # 否则轨迹会被拆成新 ID，车牌结果一起丢失。
                    # 门限随「多久没匹配上」放宽：小目标（宽 40px）以 600px/s
                    # 横穿时，一帧就走出半个车身，固定 0.7 倍宽度接不上。
                    dcx = det["bbox"][0] + det["bbox"][2] * 0.5 - (pred[0] + pred[2] * 0.5)
                    dcy = det["bbox"][1] + det["bbox"][3] * 0.5 - (pred[1] + pred[3] * 0.5)
                    gap = max(0.0, ts - track.detect_ts)
                    # 只给「刚漏检一两帧」的轨迹用中心距离兜底；隔了很久还硬接会
                    # 把旧轨迹接到相邻的另一辆车上（框从一处瞬移到另一处，ID 互跳）。
                    if gap > BY_DIST_MAX_GAP:
                        continue
                    grow = 1.0 + min(gap, BY_DIST_MAX_GAP) * 2.0
                    reach_x = max(pred[2], det["bbox"][2]) * 0.7 * grow
                    reach_y = max(pred[3], det["bbox"][3]) * 0.7 * grow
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
        lost_ids = [tid for tid, t in self.tracks.items() if not t.active]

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
        rest_t = [tid for tid in lost_ids]
        if rest_t and rest_d:
            pairs4, used_t4, _ = self._assign(rest_t, rest_d, ts, self.iou_thr)
            used_t.update(used_t4)
            det_pairs.extend(pairs4)

        # 5) 没匹配上的检测：新建轨迹。低分框（< high_thr）只用于延续已有轨迹、
        #    不用于新建（ByteTrack 约定），否则残留的低分重复框会不断派生新轨迹。
        matched_det_ids = {id(det) for _, det in det_pairs}
        occupied = [(det["cls"], list(det["bbox"])) for _, det in det_pairs]
        # 现有活动轨迹的平滑框也参与查重：模型对同一辆车的框上下/大小抖动时，新框
        # 可能某帧与旧轨迹预测框 IoU 不够而另建新轨，导致同一辆车短暂出现两个框
        active_boxes = [(t.cls, list(t.bbox)) for t in self.tracks.values() if t.active]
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
            track.detect_ts = ts
            track.first_detect_ts = ts
            track.vel_ts = ts
            # 首帧就当作 1 次命中，连续匹配到 confirm_hits 帧才向外部“报到”
            track.confirmed = self.confirm_hits <= 1
            self.tracks[self._next_id] = track
            self._next_id += 1
            occupied.append((det["cls"], list(det["bbox"])))

        for tid, det in det_pairs:
            track = self.tracks[tid]
            # 两帧中心差分求速度（EMA 平滑），框跟随本次检测
            track.update_det(det["bbox"], ts)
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
            if track.hits >= self.confirm_hits \
                    and ts - track.first_detect_ts >= min_span:
                track.confirmed = True

        # 同一目标只保留一条轨迹：新确认轨迹与更早的已确认活动轨迹高度重叠时丢弃
        # 后者（保留 id 更小/更早建立的），避免同一辆车套两个框、两个 ID 来回跳
        confirmed = sorted((t for t in self.tracks.values() if t.confirmed and t.active),
                           key=lambda t: t.id)
        for i, t in enumerate(confirmed):
            if i and any(self._is_duplicate({"cls": t.cls, "bbox": t.bbox}, o.cls, o.bbox)
                         for o in confirmed[:i]):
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
            hide_sec = LOST_HIDE_SEC
            if track.cls in VEHICLE_CLASSES:
                w_norm = track.bbox[2] / max(track.px_scale, 1e-6)
                if w_norm < 120.0:
                    hide_sec = LOST_HIDE_SMALL_SEC
            else:
                hide_sec = NONVEH_HIDE_SEC
            if ts - track.detect_ts > hide_sec or now - track.last_seen > self.max_lost:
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
                vx = max(-bw * EXTRAP_POS_RATIO,
                         min(bw * EXTRAP_POS_RATIO, track.vel[0] * EXTRAP_MAX_SEC))
                vy = max(-bh * EXTRAP_POS_RATIO,
                         min(bh * EXTRAP_POS_RATIO, track.vel[1] * EXTRAP_MAX_SEC))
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
