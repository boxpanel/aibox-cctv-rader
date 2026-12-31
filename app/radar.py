# -*- coding: utf-8 -*-
"""多通道雷达接入：数据源（模拟/串口）、地面投影标定、与摄像头目标匹配。

坐标系（雷达与摄像头同杆同向安装）：
  - 原点：立杆地面投影点；+X 沿摄像头光轴指向道路前方（距离，米）；
  - +Y 指向画面右侧（横向，米）；速度 vx/vy 单位为 m/s。
  - 极坐标输入（距离 + 方位角）按 x = r·cos(az)、y = r·sin(az) 换算，az 右偏为正。

标定：
  - 在页面上用若干组「雷达目标 (X,Y) ↔ 画面车辆框底部接地点 (u,v)」对应点，
    拟合地面平面到图像平面的单应矩阵 H 并保存到 radar_calib.json。
  - 匹配时用 H⁻¹ 把摄像头框底边中点反投影到地面，与同一时刻的雷达目标按
    纵向/横向距离门限做贪心关联；关联成功后把雷达 ID/距离/速度挂到 Track 上。
  - 未关联的雷达目标作为“雷达辅助发现”的候选框输出（radar_only=True）。

串口协议：XG 3D 定位雷达二进制协议（见 RadarFrameParser）：
  7E 7E | ID号(2) | 操作类型(1, 0x22=发送数据) | 目标数 N(1) |
  N × [左右(1: 01 法线左 / 02 法线右) 距离(2, 0.01m) 速度(2, 0.1km/h) 横向距离(1, 0.1m)] |
  EF EF
  帧长 = 8 + 6N，数据不定长；协议不带单目标 ID，由管理器按位置/速度做帧间关联生成。
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tracker import VEHICLE_CLASSES

log = logging.getLogger(__name__)

CALIB_PATH = Path(__file__).resolve().parent.parent / "radar_calib.json"

RADAR_TTL = 0.4  # 雷达目标超过多久没再出现在帧里视为丢失（秒）：10Hz 帧允许漏 3 帧
MATCH_TTL = 1.2  # 摄像头轨迹上的雷达绑定超过多久没更新就清掉（秒）
CALIB_MAX_MEAN_ERR = 25.0  # 标定平均重投影误差上限（像素），超过说明配对错了/画面没冻结
CALIB_MAX_PAIR_ERR = 60.0  # 单个配对点最大误差上限（像素）
SIM_LANES = (-5.6, 1.8, 5.6)  # 模拟车道相对立杆的横向偏移（米，负=法线左 / 正=法线右）


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class RadarTarget:
    rid: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    ts: float = 0.0
    channel: str = ""

    @property
    def range(self) -> float:
        return math.hypot(self.x, self.y)


# ---------------------------------------------------------------------------
# 单应矩阵（地面平面 <-> 图像平面）
# ---------------------------------------------------------------------------
def _apply_h(H, x: float, y: float):
    """按 3x3 单应矩阵把 (x,y) 投到 (u,v)；w<=0（相机后方/分母为 0）返回 None。"""
    w = H[2][0] * x + H[2][1] * y + H[2][2]
    if abs(w) < 1e-9:
        return None
    u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w
    v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w
    if not (math.isfinite(u) and math.isfinite(v)) or u < -1e5 or v < -1e5:
        return None
    return u, v


def _fit_homography(pairs):
    """最小二乘 DLT 拟合 H（雷达平面 -> 图像），返回 (H 3x3 列表, 平均误差, 最大误差)。"""
    if len(pairs) < 4:
        raise ValueError("至少需要 4 组对应点")
    src = np.array([[p[0], p[1]] for p in pairs], dtype=float)
    dst = np.array([[p[2], p[3]] for p in pairs], dtype=float)

    # 归一化提高数值稳定性
    def _norm(pts):
        mean = pts.mean(axis=0)
        d = np.sqrt(((pts - mean) ** 2).sum(axis=1)).mean()
        s = math.sqrt(2.0) / d if d > 1e-9 else 1.0
        T = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1.0]])
        hom = np.column_stack([pts, np.ones(len(pts))])
        return (T @ hom.T).T[:, :2], T

    sn, Ts = _norm(src)
    dn, Td = _norm(dst)
    rows = []
    for (x, y), (u, v) in zip(sn, dn):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ hn @ Ts
    norm = float(np.linalg.norm(H))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("标定点退化为共线/重合，无法求单应矩阵")
    # 单应矩阵整体缩放等价，但 H[2,2] 本身可以是 0（地面投影到地平线），按范数归一
    H = H / norm
    h_list = [[float(v) for v in row] for row in H]
    errs = []
    for x, y, u, v in pairs:
        p = _apply_h(h_list, x, y)
        if p is None:
            errs.append(1e6)
        else:
            errs.append(math.hypot(p[0] - u, p[1] - v))
    return h_list, sum(errs) / len(errs), max(errs)


class RadarCalibration:
    def __init__(self, H, width: int, height: int, err: float = 0.0):
        self.H = [[float(v) for v in row] for row in H]
        Hn = np.asarray(self.H, dtype=float)
        self.Hinv = np.linalg.inv(Hn).tolist()
        self.width = int(width) if width else 1920
        self.height = int(height) if height else 1080
        self.err = float(err)
        # 地平线（地面无穷远线）在图像中的方程 n·[u,v,1]=0；用画面底部中心
        # （固定摄像头下恒为路面）定符号，落在另一侧的点即高于地平线。
        n = np.cross(Hn[:, 0], Hn[:, 1])
        ref = n[0] * self.width * 0.5 + n[1] * self.height + n[2]
        sign = 1.0 if ref >= 0 else -1.0
        self._horizon = [float(n[0] * sign), float(n[1] * sign), float(n[2] * sign)]

    def is_ground_pixel(self, u: float, v: float, frame_w=None, frame_h=None) -> bool:
        """判断投影点是否位于地平线以下（地面侧）。"""
        sx, sy = self._scale(frame_w, frame_h)
        u, v = u / sx, v / sy
        return self._horizon[0] * u + self._horizon[1] * v + self._horizon[2] > 0.0

    def _scale(self, fw, fh):
        fw = float(fw) if fw else float(self.width)
        fh = float(fh) if fh else float(self.height)
        return fw / self.width, fh / self.height

    def project(self, x: float, y: float, frame_w=None, frame_h=None):
        """雷达地面坐标 (x,y) → 当前画面像素 (u,v)。"""
        p = _apply_h(self.H, x, y)
        if p is None:
            return None
        sx, sy = self._scale(frame_w, frame_h)
        return p[0] * sx, p[1] * sy

    def inverse(self, u: float, v: float, frame_w=None, frame_h=None):
        """画面像素 (u,v) → 雷达地面坐标 (x,y)。"""
        sx, sy = self._scale(frame_w, frame_h)
        return _apply_h(self.Hinv, u / sx, v / sy)

    def to_dict(self) -> dict:
        return {
            "H": self.H,
            "width": self.width,
            "height": self.height,
            "error_px": round(self.err, 2),
        }


def _load_calib() -> RadarCalibration | None:
    if not CALIB_PATH.exists():
        return None
    try:
        data = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
        err = float(data.get("error_px", 0.0))
        if err > CALIB_MAX_MEAN_ERR:
            log.warning("雷达标定文件误差过大(%.1fpx)，已忽略，请重新标定", err)
            return None
        return RadarCalibration(data["H"], data.get("width", 1920),
                                data.get("height", 1080), err)
    except Exception as exc:
        log.warning("雷达标定文件读取失败: %s", exc)
        return None


# ---------------------------------------------------------------------------
# 雷达数据源
# ---------------------------------------------------------------------------
def encode_frame(dev: bytes, targets) -> bytes:
    """把 [(x, y, vx), ...] 按 XG 3D 协议编码成二进制帧（模拟源 / 测试用）。

    坐标约定与解析器一致：x 前向米、y 横向米（+右/-左）、vx 前向速度 m/s。
    """
    count = min(len(targets), 64)
    out = bytearray(b"\x7e\x7e" + dev + bytes([0x22, count]))
    for x, y, vx in targets[:count]:
        side = 0x02 if y >= 0 else 0x01
        dist = max(0.0, min(655.35, math.hypot(x, y)))
        lateral = max(0.0, min(25.5, abs(y)))
        # 速度字段：有符号 16 位，单位 0.1km/h；编码与解析器共用 SPEED_SIGN
        val = int(round(vx * 3.6 * 10.0 / SPEED_SIGN))
        val = max(-32768, min(32767, val)) & 0xFFFF
        out.append(side)
        out += int(round(dist * 100)).to_bytes(2, "big")
        out += val.to_bytes(2, "big")
        out.append(int(round(lateral * 10)))
    out += b"\xef\xef"
    return bytes(out)


def _virtual_ground(u: float, v: float, w: float, h: float):
    """模拟雷达跟随画面车辆时用的虚拟地面投影（画面像素 -> 虚拟地面米）。

    仅为联调：给画面里实际检测到的车辆反推一个自洽的地面坐标 (x,y) 作为雷达
    模拟源，页面标定拟合出的单应矩阵与它一致后，匹配链路即可端到端验证。
    返回 None 表示该像素点在虚拟地平线以上/距离或横向超出范围，跳过。
    """
    horizon = 0.10 * h
    if v <= horizon + 4.0 or v >= h - 3.0:  # 地平线以上或贴画面底边被裁掉，接地点不可靠
        return None
    k = (h - 2.0 - horizon) * 6.0
    x = k / (v - horizon)
    if x < 5.0 or x > 240.0:
        return None
    f = 2200.0 * (w / 1920.0)
    y = (u - w * 0.5) * x / max(f, 1.0)
    if abs(y) > 24.0:
        return None
    return x, y


def make_track_provider(tracker, weak_provider=None):
    """给模拟雷达提供画面里的车辆（框 + 像素速度）。

    除已确认/未确认的活动车辆轨迹外，还可传入 weak_provider（返回检测器的弱检出
    列表，bbox 为归一化 [x,y,w,h]），把低于正式置信度阈值但已超过半阈值的车辆也
    投影成雷达目标，这样画面里有多辆车时雷达目标列表不会只剩一两辆。
    """
    prev_weak: list[tuple[float, float, float]] = []   # (u, v, ts)：弱检出底边中点，用于估像素速度

    def _provide():
        fs = tracker.frame_size
        if not fs or fs[0] <= 0 or fs[1] <= 0:
            return None
        try:
            tracks = list(tracker.tracks.values())
        except Exception:
            return None
        fw, fh = float(fs[0]), float(fs[1])
        items = []
        boxes = []      # 已加入的像素框，用于弱检出与轨迹去重
        for t in tracks:
            if not getattr(t, "active", False):
                continue
            if t.cls not in VEHICLE_CLASSES:
                continue
            b = tuple(float(v) for v in t.bbox)
            items.append((b, tuple(float(v) for v in t.vel)))
            boxes.append(b)
        if weak_provider is not None:
            try:
                weak = weak_provider() or []
            except Exception:
                weak = []
            now = time.time()
            prev = [p for p in prev_weak if now - p[2] <= 0.6]
            cur: list[tuple[float, float, float]] = []
            for det in weak:
                if det.get("cls") not in VEHICLE_CLASSES:
                    continue
                nb = det.get("bbox") or []
                if len(nb) != 4:
                    continue
                bx = float(nb[0]) * fw
                by = float(nb[1]) * fh
                bw = float(nb[2]) * fw
                bh = float(nb[3]) * fh
                if bw < 14.0 or bh < 10.0:        # 太小/太远的框投影不可靠
                    continue
                if bw > fw * 0.6 or bh > fh * 0.7:  # 异常大框（误检/裁剪框）不要
                    continue
                cx, cy = bx + bw * 0.5, by + bh * 0.5
                dup = False
                for ex, ey, ew, eh in boxes:
                    if (abs(cx - (ex + ew * 0.5)) < 0.65 * min(bw, ew)
                            and abs(cy - (ey + eh * 0.5)) < 0.65 * min(bh, eh)):
                        dup = True
                        break
                if dup:
                    continue
                boxes.append((bx, by, bw, bh))
                # 像素速度：找上一帧最近的弱检出框做差分（找不到按静止处理）
                u, v = cx, by + bh
                vel = (0.0, 0.0)
                best_d, best_p = 1e9, None
                for pu, pv, pts in prev:
                    d = abs(pu - u) + abs(pv - v)
                    if d < best_d:
                        best_d, best_p = d, (pu, pv, pts)
                if best_p is not None and best_d < 80.0 and now - best_p[2] > 0.02:
                    dts = now - best_p[2]
                    vel = ((u - best_p[0]) / dts, (v - best_p[1]) / dts)
                cur.append((u, v, now))
                items.append(((bx, by, bw, bh), vel))
                if len(items) >= 16:
                    break
            prev_weak[:] = cur
        if not items:
            return None
        return fw, fh, items
    return _provide


class SimulatedRadarSource:
    """模拟多通道雷达：生成 XG 3D 协议二进制帧，再走与串口完全相同的解析器。

    有摄像头画面时跟随画面里实际检测到的车辆（按虚拟地面投影反推距离/速度），
    这样标定和匹配可以端到端验证；没有画面/车辆时退回 3 条虚拟车道的合成目标。
    帧内不带单目标 ID，由管理器帧间关联生成“雷达 ID 号-序号”（如 3D02-1）。
    """

    DEV_ID = b"\x3d\x02"  # 协议样例中的雷达 ID 号 3D 02

    LIVE_HOLD = 1.2    # 画面目标短暂丢检时沿用上一帧目标，避免与合成目标来回混用

    def __init__(self, provider=None):
        self._t0 = time.time()
        self._parser = RadarFrameParser()
        self._provider = provider
        self._last_live = None
        self._last_live_ts = 0.0

    def open(self):
        pass

    def close(self):
        pass

    def _live_targets(self):
        if self._provider is None:
            return None
        try:
            data = self._provider()
        except Exception:
            return None
        if not data:
            return None
        fw, fh, boxes = data
        raw = []
        for bbox, vel in boxes:
            bx, by, bw, bh = bbox
            u = bx + bw * 0.5
            v = by + bh
            g = _virtual_ground(u, v, fw, fh)
            if g is None:
                continue
            x, y = g
            g2 = _virtual_ground(u + vel[0] * 0.12, v + vel[1] * 0.12, fw, fh)
            vx = max(-60.0, min(60.0, (g2[0] - x) / 0.12)) if g2 else 0.0
            raw.append((x, y, vx))
        return raw or None

    def _synthetic_targets(self):
        elapsed = time.time() - self._t0
        lanes = [
            # (y, 方向(+1 远离 / -1 驶近), 车速 m/s, 初始距离 m, 间距 m, 车数)
            (SIM_LANES[0], 1.0, 18.0, 20.0, 85.0, 2),
            (SIM_LANES[1], -1.0, 21.0, 150.0, 95.0, 1),
            (SIM_LANES[2], 1.0, 24.0, 55.0, 90.0, 2),
        ]
        span = 170.0
        raw = []
        for y, sign, speed, x0, gap, count in lanes:
            for k in range(count):
                v = x0 + k * gap + sign * speed * elapsed
                x = 12.0 + (v % span)
                raw.append((x, y, speed * sign))
        return raw

    def read(self) -> list[RadarTarget]:
        raw_targets = self._live_targets()
        now = time.time()
        if raw_targets is not None:
            self._last_live = raw_targets
            self._last_live_ts = now
        elif self._last_live is not None and now - self._last_live_ts <= self.LIVE_HOLD:
            # 短暂丢检：按速度推进一步后沿用上一帧画面目标，不与 3 车道合成目标混用
            dt = now - self._last_live_ts
            raw_targets = [
                (max(4.0, min(240.0, x + vx * dt)), y, vx)
                for x, y, vx in self._last_live
            ]
        else:
            raw_targets = self._synthetic_targets()
        frame = encode_frame(self.DEV_ID, raw_targets)
        out: list[RadarTarget] = []
        for parsed in self._parser.feed(frame):
            out.extend(parsed)
        return out


SPEED_SIGN = 1.0  # 速度方向：默认正数=远离雷达；若设备以正数表示靠近，改成 -1.0


class RadarFrameParser:
    """XG 3D 定位雷达二进制协议解析器（支持分包/粘包/错帧重同步）。

    帧结构见模块说明：7E 7E | ID(2) | 类型(1) | N(1) | N×6B | EF EF
    - 距离：0.01m；速度：有符号 16 位，0.1km/h（负数表示靠近）；横向距离：0.1m
    - 左右：01=雷达法线左侧（映射到 y<0），02=右侧（y>0）
    - x（前向距离）= sqrt(距离² - 横向距离²)
    - 协议无单目标 ID；channel 填帧里的雷达 ID 号，rid 留空由管理器分配。
    """

    HEADER = b"\x7e\x7e"
    FOOTER = b"\xef\xef"
    MAX_TARGETS = 64

    def __init__(self):
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[list[RadarTarget]]:
        if data:
            self._buf.extend(data)
        frames: list[list[RadarTarget]] = []
        while True:
            idx = self._buf.find(self.HEADER)
            if idx < 0:
                if len(self._buf) > 1:
                    del self._buf[:-1]  # 末尾可能是半个包头
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < 6:
                break
            count = self._buf[5]
            if count > self.MAX_TARGETS:
                del self._buf[:1]  # 假包头，后移一字节重新同步
                continue
            total = 8 + 6 * count
            if len(self._buf) < total:
                break
            raw = bytes(self._buf[:total])
            if raw[-2:] != self.FOOTER:
                del self._buf[:1]
                continue
            del self._buf[:total]
            frames.append(parse_frame(raw))
        return frames


def parse_frame(raw: bytes) -> list[RadarTarget]:
    """解析一整帧（含 7E7E 包头和 EFEF 包尾）。"""
    if len(raw) < 8 or raw[:2] != RadarFrameParser.HEADER:
        return []
    op = raw[4]
    if op != 0x22:  # 非“发送数据”类型不解析
        return []
    dev = raw[2:4].hex().upper()
    count = raw[5]
    now = time.time()
    out: list[RadarTarget] = []
    pos = 6
    for _ in range(count):
        if pos + 6 > len(raw) - 2:
            break
        side = raw[pos]
        dist = int.from_bytes(raw[pos + 1:pos + 3], "big") * 0.01
        sp = int.from_bytes(raw[pos + 3:pos + 5], "big")
        if sp >= 0x8000:  # 有符号 16 位补码
            sp -= 0x10000
        kmh = sp * 0.1 * SPEED_SIGN
        lateral = raw[pos + 5] * 0.1
        pos += 6
        forward = math.sqrt(max(0.0, dist * dist - lateral * lateral))
        y = lateral if side == 0x02 else -lateral
        out.append(RadarTarget(
            rid="", x=forward, y=y, vx=kmh / 3.6, vy=0.0,
            ts=now, channel=dev,
        ))
    return out


class SerialRadarSource:
    """串口雷达：按字节流读取并做帧解析（无 pyserial 时抛错）。"""

    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = int(baud)
        self._ser = None
        self._parser = RadarFrameParser()

    def open(self):
        try:
            import serial  # type: ignore
        except Exception as exc:
            raise RuntimeError("未安装 pyserial（pip install pyserial）") from exc
        self._ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self._parser = RadarFrameParser()

    def close(self):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def read(self) -> list[RadarTarget]:
        if self._ser is None:
            return []
        waiting = getattr(self._ser, "in_waiting", 0)
        data = self._ser.read(waiting if waiting > 0 else 1)
        if not data:
            return []
        out: list[RadarTarget] = []
        for frame in self._parser.feed(data):
            out.extend(frame)
        return out


# ---------------------------------------------------------------------------
# 管理器
# ---------------------------------------------------------------------------
class RadarManager:
    def __init__(self):
        self._lock = threading.Lock()
        mode = (os.getenv("RADAR_MODE") or "off").strip().lower()
        self._mode = mode if mode in ("off", "sim", "serial") else "off"
        self._port = os.getenv("RADAR_PORT", "COM3")
        try:
            self._baud = int(os.getenv("RADAR_BAUD", "115200") or 115200)
        except ValueError:
            self._baud = 115200
        self._source = None
        self._source_key = None
        self._targets: dict[str, RadarTarget] = {}
        self._first_seen: dict[str, float] = {}
        # 协议不带单目标 ID 时的帧间关联状态：radar_id -> 最近位置/速度/通道
        self._local_tracks: dict[str, dict] = {}
        self._rid_seq: dict[str, int] = {}
        self._last_rx = 0.0
        self._error = ""
        self._calib: RadarCalibration | None = _load_calib()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # 模拟源跟随画面车辆用：由检测管线注册的 (frame_w, frame_h, [(bbox, vel)]) 提供者
        self._live_provider = None

    # ---------- 生命周期 ----------
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="radar")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._close_source()

    def set_live_provider(self, provider) -> None:
        """注册“当前画面车辆”提供者，模拟雷达会跟随这些车辆生成协议帧。"""
        self._live_provider = provider

    def _close_source(self):
        src, self._source = self._source, None
        self._source_key = None
        if src is not None:
            try:
                src.close()
            except Exception:
                pass

    def _loop(self):
        while not self._stop.is_set():
            with self._lock:
                mode, port, baud = self._mode, self._port, self._baud
            key = (mode, port, baud) if mode == "serial" else (mode,)
            try:
                if key != self._source_key:
                    self._close_source()
                    with self._lock:
                        self._targets.clear()
                        self._first_seen.clear()
                        self._local_tracks.clear()
                        self._rid_seq.clear()
                        self._error = ""
                    if mode == "sim":
                        src = SimulatedRadarSource(
                            lambda: self._live_provider() if self._live_provider else None)
                        src.open()
                    elif mode == "serial":
                        src = SerialRadarSource(port, baud)
                        src.open()
                    else:
                        src = None
                    self._source = src
                    self._source_key = key
                if self._source is not None:
                    items = self._source.read()
                    now = time.time()
                    if items:
                        with self._lock:
                            self._assign_ids_locked(items, now)
                            for t in items:
                                if not t.ts:
                                    t.ts = now
                                self._first_seen.setdefault(t.rid, now)
                                self._targets[t.rid] = t
                            self._last_rx = now
                            self._targets = {k: v for k, v in self._targets.items()
                                             if now - v.ts <= RADAR_TTL}
                            self._first_seen = {k: v for k, v in self._first_seen.items()
                                                if k in self._targets}
                            self._error = ""
                    if self._source is None:
                        pass
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
                    self._targets.clear()
                    self._local_tracks.clear()
                    self._rid_seq.clear()
                self._close_source()
                log.warning("雷达数据源异常: %s", exc)
                self._stop.wait(1.0)
                continue
            if self._source is None:
                self._stop.wait(0.2)
            else:
                self._stop.wait(0.1)

    def _assign_ids_locked(self, items: list[RadarTarget], now: float) -> None:
        """协议不带单目标 ID 时，按位置/速度把本帧目标关联到已有轨迹并分配稳定 rid。

        按雷达 ID 号（channel）分别维护；横向门限收紧避免相邻车道串目标，
        纵向门限随距离放宽；1.5s 未再出现的轨迹丢弃。
        """
        pending = [t for t in items if not t.rid]
        if not pending:
            return
        live = {k: v for k, v in self._local_tracks.items() if now - v["ts"] <= 1.5}
        cands = []
        for idx, t in enumerate(pending):
            for rid, st in live.items():
                if st["channel"] != t.channel:
                    continue
                dt = max(-0.2, min(0.5, t.ts - st["ts"]))
                px = st["x"] + st["vx"] * dt
                py = st["y"] + st["vy"] * dt
                dx = abs(t.x - px)
                dy = abs(t.y - py)
                gx = max(5.0, 0.12 * max(t.x, px))
                gy = max(2.0, 0.04 * max(t.x, px))
                if dx > gx or dy > gy:
                    continue
                cands.append(((dx / gx) ** 2 + (dy / gy) ** 2, idx, rid))
        cands.sort(key=lambda c: c[0])
        assigned = {}
        used_idx, used_rid = set(), set()
        for _, idx, rid in cands:
            if idx in used_idx or rid in used_rid:
                continue
            used_idx.add(idx)
            used_rid.add(rid)
            assigned[idx] = rid
        for idx, t in enumerate(pending):
            rid = assigned.get(idx)
            if rid is None:
                ch = t.channel or "0"
                seq = self._rid_seq.get(ch, 0) + 1
                while f"{ch}-{seq}" in live:
                    seq += 1
                self._rid_seq[ch] = seq
                rid = f"{ch}-{seq}"
            t.rid = rid
            live[rid] = {
                "x": t.x, "y": t.y, "vx": t.vx, "vy": t.vy,
                "ts": t.ts, "channel": t.channel,
            }
        self._local_tracks = live

    # ---------- 配置 / 标定 ----------
    def set_config(self, mode: str | None = None, port: str | None = None,
                   baud: int | None = None) -> dict:
        with self._lock:
            if mode is not None:
                m = str(mode).strip().lower()
                if m not in ("off", "sim", "serial"):
                    raise ValueError("mode 只能是 off / sim / serial")
                self._mode = m
            if port:
                self._port = str(port).strip()
            if baud:
                self._baud = int(baud)
            self._error = ""
        return self.status()

    def set_calibration(self, pairs, width: int = 1920, height: int = 1080) -> dict:
        clean = []
        for p in pairs or []:
            if isinstance(p, dict):
                vals = (p.get("x"), p.get("y"), p.get("u"), p.get("v"))
            else:
                vals = tuple(p)
            if len(vals) != 4:
                continue
            try:
                clean.append(tuple(float(v) for v in vals))
            except (TypeError, ValueError):
                continue
        H, mean_err, max_err = _fit_homography(clean)
        if mean_err > CALIB_MAX_MEAN_ERR or max_err > CALIB_MAX_PAIR_ERR:
            raise ValueError(
                f"标定点误差过大（平均 {mean_err:.1f}px，最大 {max_err:.1f}px），"
                "请确认配对的是同一辆车（可先冻结画面再按编号配对）")
        calib = RadarCalibration(H, width, height, mean_err)
        CALIB_PATH.write_text(json.dumps({
            "H": calib.H,
            "width": calib.width,
            "height": calib.height,
            "error_px": round(calib.err, 2),
            "max_error_px": round(max_err, 2),
            "updated": time.time(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        with self._lock:
            self._calib = calib
        log.info("雷达标定完成：%d 组点，平均重投影误差 %.1fpx", len(clean), mean_err)
        return self.status()

    def clear_calibration(self) -> dict:
        with self._lock:
            self._calib = None
        try:
            CALIB_PATH.unlink(missing_ok=True)
        except Exception:
            pass
        return self.status()

    # ---------- 查询 ----------
    def active_targets(self, now: float | None = None, max_age: float = 0.8) -> list[RadarTarget]:
        now = time.time() if now is None else float(now)
        with self._lock:
            items = list(self._targets.values())
        return [t for t in items if now - t.ts <= max_age and t.ts - now <= 0.5]

    def snapshot_enabled(self) -> bool:
        """快照是否需要叠加雷达候选框（无锁快速判断，mode=off/无标定直接跳过）。"""
        return self._mode != "off" and self._calib is not None

    def _calib_copy(self):
        with self._lock:
            return self._calib

    def status(self, now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        with self._lock:
            mode, port, baud, err = self._mode, self._port, self._baud, self._error
            last_rx = self._last_rx
        calib = self._calib_copy()
        tlist = []
        for t in self.active_targets(now, max_age=1.0):
            item = {
                "id": t.rid,
                "x": round(t.x, 2),
                "y": round(t.y, 2),
                "vx": round(t.vx, 2),
                "vy": round(t.vy, 2),
                "speed": round(t.vx, 2),
                "range": round(t.range, 2),
                "channel": t.channel,
                "age": round(max(0.0, now - t.ts), 2),
            }
            if calib is not None:
                p = calib.project(t.x, t.y, calib.width, calib.height)
                if p is not None:
                    item["pixel"] = [round(p[0], 1), round(p[1], 1)]
            tlist.append(item)
        tlist.sort(key=lambda d: d["id"])
        return {
            "mode": mode,
            "port": port,
            "baud": baud,
            "error": err,
            "ok": bool(tlist) and not err,
            "last_rx": round(last_rx, 3),
            "target_count": len(tlist),
            "targets": tlist,
            "calibrated": calib is not None,
            "calib": calib.to_dict() if calib is not None else None,
        }

    def summary(self) -> dict:
        """给 /api/status 轮询用的精简状态。"""
        s = self.status()
        return {
            "mode": s["mode"], "ok": s["ok"], "error": s["error"],
            "port": s["port"], "target_count": s["target_count"],
            "calibrated": s["calibrated"],
        }

    # ---------- 与摄像头跟踪目标匹配 ----------
    def match_tracker(self, tracker, ts: float) -> None:
        """把雷达目标按地面位置匹配到 tracker 的活动车辆轨迹上。"""
        calib = self._calib_copy()
        with self._lock:
            mode = self._mode
        vehicles = [t for t in tracker.tracks.values()
                    if t.active and t.cls in VEHICLE_CLASSES]
        if calib is None:
            for tr in vehicles:
                self._clear_binding(tr)
                self._clear_ground(tr)
            return

        fw, fh = tracker.frame_size or (calib.width, calib.height)
        # 画面车辆框底边中点 → 地面坐标：标定后对每辆活动车辆都算一份，
        # 不依赖雷达是否开启/匹配成功，供 3D 道路模拟按真实画面位置摆放车辆
        for tr in vehicles:
            bx, by, bw, bh = tr.bbox
            g = calib.inverse(bx + bw * 0.5, by + bh, fw, fh)
            if g is None:
                continue
            gx, gy = g
            if 0.5 < gx <= 400.0 and abs(gy) <= 60.0:
                tr.ground_x = float(gx)
                tr.ground_y = float(gy)
                tr.ground_ts = ts

        if mode == "off":
            for tr in vehicles:
                self._clear_binding(tr)
            return

        targets = self.active_targets(ts, max_age=0.8)

        if not targets:
            for tr in vehicles:
                if getattr(tr, "radar_id", None) and ts - tr.radar_match_ts > MATCH_TTL:
                    self._clear_binding(tr)
            return

        # 雷达目标按自身速度外推到检测时刻 ts
        pred = []
        for rt in targets:
            dt = max(-0.2, min(0.5, ts - rt.ts))
            pred.append((rt, rt.x + rt.vx * dt, rt.y + rt.vy * dt))

        cands = []
        for tr in vehicles:
            bx, by, bw, bh = tr.bbox
            # 车辆框底边中点视为接地点（固定摄像头下最贴近地面）
            g = calib.inverse(bx + bw * 0.5, by + bh, fw, fh)
            if g is None:
                continue
            gx, gy = g
            if gx <= 1.0 or gx > 400.0:
                continue
            gate_y = max(2.0, 0.04 * gx)
            gate_x = max(4.5, 0.08 * gx)
            for rt, px, py in pred:
                dx = abs(px - gx)
                dy = abs(py - gy)
                if dx > gate_x or dy > gate_y:
                    continue
                cost = (dx / gate_x) ** 2 + (dy / gate_y) ** 2
                if getattr(tr, "radar_id", None) == rt.rid:
                    cost *= 0.5  # 保持已有绑定，减少雷达 ID 在相邻轨迹间跳
                cands.append((cost, tr.id, rt, px, py))
        cands.sort(key=lambda c: c[0])

        used_t, used_r = set(), set()
        rid_owner = {}
        for _, tid, rt, px, py in cands:
            if tid in used_t or rt.rid in used_r:
                continue
            used_t.add(tid)
            used_r.add(rt.rid)
            rid_owner[rt.rid] = tid
            tr = tracker.tracks[tid]
            tr.radar_id = rt.rid
            tr.radar_x = float(px)
            tr.radar_y = float(py)
            tr.radar_vx = float(rt.vx)
            tr.radar_vy = float(rt.vy)
            tr.radar_match_ts = ts
            tr.radar_seen_ts = rt.ts

        # 同一雷达目标只能绑定一条轨迹：本帧被别的轨迹匹配到的旧绑定要立刻清掉，
        # 避免两条摄像头轨迹同时挂着同一个雷达 ID（漏检/遮挡时最容易出现）
        for tr in vehicles:
            rid = getattr(tr, "radar_id", None)
            if rid is None:
                continue
            owner = rid_owner.get(rid)
            if owner is not None and owner != tr.id:
                self._clear_binding(tr)

        # 雷达 ID 贯穿：摄像头新轨迹匹配到同一雷达 ID 时，沿用旧轨迹的车牌缓存
        for tid in used_t:
            tr = tracker.tracks[tid]
            if not tr.plate:
                self._inherit_plate(tr, tracker)

        # 超时未再匹配上的绑定清掉，避免卡片显示过期距离/速度
        for tr in tracker.tracks.values():
            rid = getattr(tr, "radar_id", None)
            if rid is None:
                continue
            now = ts
            if not hasattr(tr, "radar_match_ts") or tr.radar_match_ts <= 0:
                self._clear_binding(tr)
            elif now - tr.radar_match_ts > MATCH_TTL:
                self._clear_binding(tr)

    @staticmethod
    def _clear_binding(tr) -> None:
        for name in ("radar_id", "radar_x", "radar_y", "radar_vx", "radar_vy",
                     "radar_match_ts", "radar_seen_ts"):
            if hasattr(tr, name):
                setattr(tr, name, None if name == "radar_id" else 0.0)

    @staticmethod
    def _clear_ground(tr) -> None:
        if hasattr(tr, "ground_x"):
            tr.ground_x = None
            tr.ground_y = None
            tr.ground_ts = 0.0

    @staticmethod
    def _inherit_plate(tr, tracker) -> None:
        for other in tracker.tracks.values():
            if other is tr or other.id == tr.id:
                continue
            if getattr(other, "radar_id", None) != tr.radar_id:
                continue
            if not other.plate:
                continue
            for name in ("plate", "plate_conf", "plate_valid", "plate_bbox",
                         "plate_rel", "plate_quad_rel", "plate_quad", "plate_jpeg",
                         "plate_rel_target", "plate_quad_rel_target", "plate_rel_t",
                         "plate_ref_w", "plate_ref_h", "plate_votes",
                         "ocr_attempts", "ocr_last"):
                if hasattr(other, name):
                    setattr(tr, name, copy.deepcopy(getattr(other, name)))
            try:
                from .state import state
                if tr.plate_jpeg:
                    state.set_plate_image(tr.id, tr.plate_jpeg)
            except Exception:
                pass
            log.info("雷达 ID=%s 延续车牌缓存 #%s → #%s", tr.radar_id, other.id, tr.id)
            return

    # ---------- 雷达辅助发现：未匹配目标的候选框 ----------
    def extra_snapshot(self, now: float, used_rids, frame_size=None,
                       max_extrap: float = 0.35) -> list[dict]:
        calib = self._calib_copy()
        with self._lock:
            mode = self._mode
            if mode == "off" or calib is None:
                return []
            first_seen = dict(self._first_seen)
        fw, fh = frame_size if frame_size else (calib.width, calib.height)
        out = []
        for rt in self.active_targets(now, max_age=1.0):
            if rt.rid in used_rids:
                continue
            dt = max(-0.2, min(max_extrap, now - rt.ts))
            x = rt.x + rt.vx * dt
            y = rt.y + rt.vy * dt
            if x <= 1.0 or x > 400.0:
                continue
            box = self._estimate_box(calib, x, y, rt, fw, fh)
            if box is None:
                continue
            bbox, vpx, vpy = box
            age = max(0.0, now - rt.ts)
            first = first_seen.get(rt.rid, rt.ts)
            u = bbox[0] + bbox[2] * 0.5
            v = bbox[1] + bbox[3]
            out.append({
                "id": f"R{rt.rid}",
                "cls": "car",
                "label": "雷达目标",
                "conf": 0.0,
                "bbox": [round(v, 1) for v in bbox],
                "vel": [round(vpx, 1), round(vpy, 1)],
                "seen": round(rt.ts, 3),
                "age": round(age, 3),
                "center": [round(u, 1), round(v - bbox[3] * 0.5, 1)],
                "plate": None,
                "plate_conf": 0,
                "plate_bbox": None,
                "plate_quad": None,
                "plate_img": False,
                "first_seen": round(first, 2),
                "last_seen": round(rt.ts, 2),
                "duration": round(max(0.0, rt.ts - first), 2),
                "frames": 0,
                "active": True,
                "radar_only": True,
                "radar_id": rt.rid,
                "radar_x": round(x, 2),
                "radar_y": round(y, 2),
                "radar_dist": round(math.hypot(x, y), 2),
                "radar_speed": round(rt.vx, 2),
                "radar_vx": round(rt.vx, 2),
                "radar_vy": round(rt.vy, 2),
                "radar_channel": rt.channel,
                "radar_age": round(age, 2),
            })
        return out

    @staticmethod
    def _estimate_box(calib: RadarCalibration, x: float, y: float,
                      rt: RadarTarget, frame_w, frame_h):
        """由雷达地面点估算画面框：底边中点为投影接地点，宽度按车身 1.8m 投影。"""
        p = calib.project(x, y, frame_w, frame_h)
        if p is None:
            return None
        u, v = p
        # 地面点投影到地平线以上/画面外说明是异常雷达点，不生成候选框
        if not calib.is_ground_pixel(u, v, frame_w, frame_h):
            return None
        if v <= 2.0 or v >= frame_h - 1.0 or u < -frame_w * 0.25 or u > frame_w * 1.25:
            return None
        pl = calib.project(x, y - 0.9, frame_w, frame_h)
        pr = calib.project(x, y + 0.9, frame_w, frame_h)
        w = abs(pr[0] - pl[0]) if (pl and pr) else 0.0
        # 太远（<12px）或异常值给个下限/上限；高度按车辆后视宽高比约 0.9 估算
        w = max(12.0, min(1600.0, w or 12.0))
        h = max(10.0, min(1600.0, w * 0.9))
        # 裁剪到画面内，裁剪后过小就不显示
        x0 = max(0.0, u - w * 0.5)
        y0 = max(0.0, v - h)
        x1 = min(float(frame_w), u + w * 0.5)
        y1 = min(float(frame_h), v)
        if x1 - x0 < 8.0 or y1 - y0 < 8.0:
            return None
        bbox = [x0, y0, x1 - x0, y1 - y0]
        p2 = calib.project(x + rt.vx * 0.1, y + rt.vy * 0.1, frame_w, frame_h)
        if p2 is not None:
            vpx = max(-2500.0, min(2500.0, (p2[0] - u) / 0.1))
            vpy = max(-2500.0, min(2500.0, (p2[1] - v) / 0.1))
        else:
            vpx = vpy = 0.0
        return bbox, vpx, vpy


manager = RadarManager()
