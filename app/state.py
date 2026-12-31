# -*- coding: utf-8 -*-
"""全局共享状态：最新画面、目标列表、运行状态。线程安全。"""
from __future__ import annotations

import json
import threading
import time

try:
    import orjson as _orjson
except Exception:  # pragma: no cover
    _orjson = None


def _json_bytes(obj) -> bytes:
    """列表类热点数据序列化：优先 orjson，缺失时回退标准库。"""
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, option=_orjson.OPT_SERIALIZE_NUMPY)
        except Exception:
            pass
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=float).encode("utf-8")


_EMPTY_TARGETS_JSON = b'{"targets":[],"count":0}'

# H.264 发送缓冲：约 4 秒（1080p60），新观众从关键帧起播
H264_BUFFER = 240
# 播放时钟快照环形缓冲：约 3 秒，覆盖前端解码缓冲与推送抖动
WALL_HISTORY = 180


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.raw_jpeg: bytes | None = None
        self.targets: list[dict] = []
        # /api/targets 的只读 JSON 字节缓存：由检测线程在 update_frame 时一次性
        # 序列化好挂出，外部 HTTP 高频轮询直接返回这份 bytes（零锁、零重复序列化）
        self.targets_json: bytes = _EMPTY_TARGETS_JSON
        self.seq = 0
        self.det_seq = 0
        self.det_ts = 0.0
        # GPU 中继下 /ws/targets 的播放时钟版本：检测线程按「已可用帧」的时刻
        # 外推好坐标再推送，前端直接画，不再自己按 relayFrameTs 二次对齐
        self.wall_targets: list[dict] = []
        # 最近若干条快照 (ts, targets)。推送和码流不同频，用环形缓冲让前端总能
        # 按自己正在显示的那一帧取到对应坐标，而不是被最新一条硬拽到前面/后面
        self.wall_history: list[tuple[float, list[dict]]] = []
        self.wall_seq = 0
        self.wall_ts = 0.0
        # H.264 通道：按顺序保留最近若干帧，新观众从关键帧起播
        self.h264_packets: list = []
        self.h264_seq = 0
        self.h264_cfg: dict | None = None
        # 服务端画框模式下，每个被编码帧对应的时间戳：前端据此在播放时
        # 把叠框对齐到正在显示的那一帧，而不是用固定延迟去猜
        self.h264_ts_map: list[tuple[float, float]] = []  # (帧时间戳, 检测结果时间戳)
        # 观看人数决定服务端需要编码哪种格式，避免两路同时编码浪费 CPU
        self.jpeg_viewers = 0
        self.h264_viewers = 0
        # 单目深度图（3D 道路重建用）：原始 uint8 灰度字节 + 尺寸 + 对应画面时间戳
        self.depth_data: bytes | None = None
        self.depth_w = 0
        self.depth_h = 0
        self.depth_ts = 0.0
        # 车道线/可行驶区掩码 + 自动地面标定（3D 道路线路重建用）
        self.roadseg_da: bytes | None = None
        self.roadseg_ll: bytes | None = None
        self.roadseg_w = 0
        self.roadseg_h = 0
        self.roadseg_ts = 0.0
        self.roadseg_calib: dict | None = None
        # WebSocket 推送唤醒：按通道登记回调（kind: h264/jpeg/targets）。
        # 以前推送循环靠 sleep(8ms) 自旋轮询，每个连接每秒上百次唤醒，主线程
        # 吃满一个核的 GIL，检测线程的 Python 侧调度被饿死（YOLO 从 12ms 拖到
        # 460ms、框跟不上画面）。改为有数据时主动唤醒，空闲连接零开销。
        self._waiters: dict[str, set] = {"h264": set(), "jpeg": set(), "targets": set()}
        # 车牌小图：track id -> JPEG 字节，供卡片展示
        self.plate_images: dict[int, bytes] = {}
        self.status = {
            "running": False,
            "source": "",
            "source_type": "",
            "message": "等待输入源",
            "error": "",
            "title": "",
            "device": "",
            "detect_fps": 0.0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "target_count": 0,
            "elapsed": 0.0,
            "started_at": 0.0,
            # 服务端画框（JPEG 通道）为 True；GPU 中继/直通模式为 False，前端需要自己叠框
            "server_draw": True,
        }

    # ---------- WebSocket 唤醒登记 ----------
    def add_waiter(self, kind: str, cb) -> None:
        with self.lock:
            self._waiters.setdefault(kind, set()).add(cb)

    def remove_waiter(self, kind: str, cb) -> None:
        with self.lock:
            self._waiters.get(kind, set()).discard(cb)

    def _wake(self, *kinds: str) -> None:
        """在锁外调用已登记的唤醒回调，通知对应通道有新数据。"""
        callbacks = []
        for kind in kinds:
            callbacks.extend(self._waiters.get(kind, ()))
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass

    def update_frame(self, jpeg: bytes | None, raw_jpeg: bytes | None, targets: list[dict], fps: float, width: int, height: int, ts: float | None = None):
        # 在锁外序列化目标列表并缓存字节：targets 是检测线程刚生成的只读快照，
        # /api/targets 的高频外部轮询直接读 targets_json，不再每次请求遍历/序列化
        try:
            targets_json = _json_bytes({"targets": targets, "count": len(targets)})
        except Exception:
            targets_json = None
        with self.lock:
            if jpeg is not None:
                self.jpeg = jpeg
                self.seq += 1
            if raw_jpeg is not None:
                self.raw_jpeg = raw_jpeg
            self.targets = targets
            if targets_json is not None:
                self.targets_json = targets_json
            self.det_seq += 1
            # 记录「被检测那一帧」的时间戳，前端才能把框精确对到画面上；
            # 用检测完成时刻会让框整体滞后一个检测周期。
            self.det_ts = ts if ts is not None else time.time()
            self.status["fps"] = round(fps, 1)
            self.status["width"] = width
            self.status["height"] = height
            self.status["target_count"] = len(targets)
        self._wake("targets", *(["jpeg"] if jpeg is not None else []))

    def update_wall_targets(self, targets: list[dict], ts: float):
        """记录按未来时刻外推好的目标快照（GPU 中继的播放时钟版本）。

        ts 是本条快照对应的「画面时刻」：坐标已经外推到这里，前端按帧时间
        取最近的一条即可，不必再用 vel 二次平移。
        """
        with self.lock:
            self.wall_targets = targets
            self.wall_ts = ts
            self.wall_seq += 1
            self.wall_history.append((ts, targets))
            if len(self.wall_history) > WALL_HISTORY:
                del self.wall_history[:len(self.wall_history) - WALL_HISTORY]
        self._wake("targets")

    def set_status(self, **kwargs):
        with self.lock:
            self.status.update(kwargs)

    def push_h264(self, ts: float, data: bytes, key: bool, cfg: dict | None = None,
                  det_ts: float | None = None):
        with self.lock:
            self.h264_seq += 1
            self.h264_packets.append((self.h264_seq, ts, data, key))
            if len(self.h264_packets) > H264_BUFFER:
                del self.h264_packets[:len(self.h264_packets) - H264_BUFFER]
            if cfg:
                self.h264_cfg = cfg
            if det_ts is not None:
                self.h264_ts_map.append((round(ts, 4), round(det_ts, 4)))
                if len(self.h264_ts_map) > 600:
                    del self.h264_ts_map[:len(self.h264_ts_map) - 600]
        self._wake("h264")

    def det_ts_for(self, frame_ts: float) -> float:
        """返回检测结果里与某个视频帧时间最接近的检测时间戳。

        服务端画框时，帧在渲染线程编码、检测结果来自检测线程，两者时间戳
        并不相等；前端按这层映射把叠框对到正在播放的那一帧。
        """
        with self.lock:
            items = self.h264_ts_map
            if not items:
                return self.det_ts
            best = min(items, key=lambda p: abs(p[0] - frame_ts))
            return best[1]

    def h264_since(self, seq: int):
        """返回 seq 之后的帧、编码配置、最新序号。

        序号是连续的，直接按偏移切片即可；不要每次都遍历整个缓冲——
        /ws/stream 会以每秒上百次的频率调用它，扫描会占满主线程并抢走
        检测线程的 GIL。
        """
        with self.lock:
            packets = self.h264_packets
            if not packets:
                return [], self.h264_cfg, self.h264_seq
            skip = seq - packets[0][0] + 1
            return packets[skip:] if skip > 0 else list(packets), self.h264_cfg, self.h264_seq

    def add_viewer(self, kind: str, delta: int):
        with self.lock:
            name = "jpeg_viewers" if kind == "jpeg" else "h264_viewers"
            setattr(self, name, max(0, getattr(self, name) + delta))

    def viewers(self):
        with self.lock:
            return self.jpeg_viewers, self.h264_viewers

    def set_plate_image(self, tid: int, data: bytes):
        with self.lock:
            self.plate_images[tid] = data
            if len(self.plate_images) > 64:
                keep = {t.get("id") for t in self.targets}
                self.plate_images = {k: v for k, v in self.plate_images.items() if k in keep}

    def get_plate_image(self, tid: int) -> bytes | None:
        with self.lock:
            return self.plate_images.get(tid)

    def set_depth(self, data: bytes, w: int, h: int, ts: float) -> None:
        with self.lock:
            self.depth_data = data
            self.depth_w = int(w)
            self.depth_h = int(h)
            self.depth_ts = float(ts)

    def get_depth(self):
        with self.lock:
            return self.depth_data, self.depth_w, self.depth_h, self.depth_ts

    def set_roadseg(self, da: bytes, ll: bytes, w: int, h: int, ts: float,
                    calib: dict | None = None) -> None:
        with self.lock:
            self.roadseg_da = da
            self.roadseg_ll = ll
            self.roadseg_w = int(w)
            self.roadseg_h = int(h)
            self.roadseg_ts = float(ts)
            self.roadseg_calib = calib

    def get_roadseg(self):
        with self.lock:
            return (self.roadseg_da, self.roadseg_ll, self.roadseg_w, self.roadseg_h,
                    self.roadseg_ts, self.roadseg_calib)

    def get(self):
        with self.lock:
            status = dict(self.status)
            return self.jpeg, self.raw_jpeg, list(self.targets), status

    def reset(self):
        with self.lock:
            self.jpeg = None
            self.raw_jpeg = None
            self.targets = []
            self.targets_json = _EMPTY_TARGETS_JSON
            self.seq = 0
            self.wall_targets = []
            self.wall_history.clear()
            self.wall_seq = 0
            self.wall_ts = 0.0
            self.h264_packets.clear()
            self.h264_seq = 0
            self.h264_cfg = None
            self.h264_ts_map.clear()
            self.plate_images.clear()
            self.depth_data = None
            self.depth_w = 0
            self.depth_h = 0
            self.depth_ts = 0.0
            self.roadseg_da = None
            self.roadseg_ll = None
            self.roadseg_w = 0
            self.roadseg_h = 0
            self.roadseg_ts = 0.0
            self.roadseg_calib = None
            self.status.update({
                "fps": 0.0, "width": 0, "height": 0,
                "target_count": 0, "elapsed": 0.0, "error": "",
            })


state = AppState()
