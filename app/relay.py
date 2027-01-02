# -*- coding: utf-8 -*-
"""GPU 中继管线：原始码流直接转发浏览器，服务端只解码给检测用。

链路：PyAV 解复用 → 原始 H.264 包经 WebSocket 透传（不重编码，画质=源）
              └→ 解码线程按需解码 → 缩到 960 宽 → YOLO → 坐标推前端叠框

为什么不用 NVDEC：PyNvVideoCodec 3.0 的网络解复用走内置 FFmpeg，未编译 TLS，
打不开 https；手工构造 PacketData 只支持裸指针，生命周期不可控。这里先用
PyAV 软解，4K 约 30fps，足够喂检测；显示端帧率不受影响（透传 60fps）。
"""
from __future__ import annotations

import base64
import json
import logging
import math
import os
import queue
import statistics
import threading
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .pipeline import (
    Pipeline, PlateWorker, PLATE_GOOD_CONF, PLATE_UPLOAD_CONF, get_detector, plate_hint,
)
from . import tracker as tracker_mod
from .autotune import AutoTuner, _edge_peak_offset, measure_box_edge_offsets
from .tracker import EXTRAP_MAX_SEC, plate_stale
from .motion import (
    CMC_ENABLED, FLOW_ENABLED, MOTION_ENABLED, MOTION_SAMPLE_INTERVAL,
    SAMPLE_W as MOTION_W, SAMPLE_H as MOTION_H, MotionTracker,
)
from . import cloud_sync
from . import radar as radar_mod
from .ocr import extract_region, warmup
from .state import state
from .timing import SegmentTimer, WindowFps

log = logging.getLogger(__name__)
# C++ sample_stats() 返回元组各字段下标（frames/inferred/dec_n + 耗时均值 + cost）
_CPP_SAMPLE_IDX = {
    "frames": 0, "inferred": 1, "dec_n": 2, "rga_ms": 3, "wait_free_ms": 4,
    "setio_ms": 5, "run_ms": 6, "get_ms": 7, "post_ms": 8, "dec_ms": 9,
    "cost_ms": 10,
}
_timer_decode = SegmentTimer("解码")
_timer_detect = SegmentTimer("检测")
_timer_ocr = SegmentTimer("车牌取图")

try:
    import av
except Exception:  # pragma: no cover
    av = None

# 检测帧宽度：直接对齐 RKNN 模型 640 输入，避免 1080p→960→640 两次缩放（省 CPU 与延迟）
DETECT_WIDTH = 640
OCR_MIN_CAR_W = 90  # 1080p 下的最小车辆宽度，4K 按比例放大；过大会漏掉远处车牌
# 建轨最小宽度（1080p）：比 OCR 门槛松，保留「远处刚出现、之后会开近」的车；
# 只挡掉十几像素宽的远景噪声（车位、反光、交通灯），它们永远读不出车牌。
# 实测 48→24 能多跟出 18% 的远景长轨迹（60~100px@4K），短噪声轨迹反而更少；
# 已对比过远景 ROI 补检（far.json）：叠加在 24 阈值上增益很小却掉 ~10% 帧率，不启用
TRACK_MIN_CAR_W = 24
# 车辆类类别（主检测与远景检测的去重按这些类别互认）
_VEHICLE_LIKE = {"car", "motorcycle", "bus", "truck", "bicycle"}
# 单核 NPU（RK3568）上 OCR 和整车检测抢同一个核：OCR 重试太密会把检测推理从
# ~450ms 拖到 700ms+（检测掉到 1.2~1.6 FPS），所以重试间隔放宽、连续失败按
# 尝试次数线性退避，每轮只优先提交车身最大（最近）的少量车辆
OCR_RETRY_SEC = 0.6  # 同一辆车两次 OCR 的最小间隔（恢复初版节奏，车牌定位更快）
OCR_RETRY_BACKOFF = 0.25  # 每失败一次间隔增加的比例
OCR_RETRY_BACKOFF_MAX = 3
OCR_BATCH = 3  # 每轮最多提交 OCR 的车辆数（非轻量化设备默认值）
# 多车同时入画时把 OCR 任务按帧摊开：每帧最多提交 1 辆，其余下一帧继续排，
# 避免同一帧连续给 OCR 线程塞多个整车裁图/CRNN 任务造成 NPU/CPU 尖峰
OCR_MAX_ENQUEUE_PER_FRAME = 1
# OCR 间隔/批量、是否双流检测、cv2 缩放线程数改由 hardware.policy() 按设备硬件档位
# 自动给出（见 app/hardware.py；CCTV_OCR_EDGE_GAP / CCTV_DETECT_QUALITY /
# CCTV_DETECT_STREAM 等环境变量仍可覆盖）
# 单条轨迹 OCR 尝试上限：OCR 与主检测抢 NPU，读不出的车牌（无牌/假牌/太小）无限重试
# 会把检测推理从 26ms 拖到 30ms；车身宽度门槛已挡住远景，8 次（≥0.6s 间隔）足够覆盖近景窗口
OCR_MAX_ATTEMPTS = 8
# 读到高置信度合法车牌后的冷却期：期间不再为了“车身框变大重定位”重复触发 NPU OCR
# （OCR 与检测共用两个 NPU 核，实测禁用 OCR 时检测推理 30.2ms→26.0ms、帧率 50→60）
OCR_GOOD_COOLDOWN_SEC = 4.0
# 已读好车牌但视角/尺度已变（plate_stale）的车辆，位置刷新扫描的最小间隔：
# 这类重定位只跑车牌定位不跑 CRNN（见 ocr.read_plate_crop locate_only），代价低，
# 不等完整 OCR 间隔（最长 3s），让快速驶近/转弯的车辆黄框能及时跟上
PLATE_RELOC_SCAN_SEC = 0.6
# 车牌样本高清抓图的最小间隔：等关键帧+解码+在 4K 裁图上重跑车牌模型开销大，
# 低清弱检出/未定位结果很密集，不节流会连续抓图把检测帧率拖垮
PLATE_SAMPLE_HI_SEC = 20.0
# 中继推送最多把检测结果外推多久：原生管线 60fps 检测，检测帧到播放帧只差
# 几十毫秒；0.65s 的旧上限会把漏检轨迹按旧速度推出几百像素（框悬在空处/乱跳）。
PUSH_EXTRAP_MAX_SEC = 0.15
# 推送快照里目标距上次检测超过这个年龄就不再下发：正常目标外推到播放时刻
# 年龄上限约 0.15s，明显超过说明检测已断档，继续画只会是停在原处的幽灵框
# （恢复检测时再瞬移回来，看起来就是框在抖）。
PUSH_VISIBLE_AGE = 0.18
# 显示流同步缓冲（毫秒）：主码流转发给浏览器的包整体延后 D ms，使浏览器上屏的
# 画面时刻落在「已有真实检测结果」的区间内（前端用检测快照插值而不是 100ms 外推）。
# 默认 150ms：必须大于检测链路延迟（~60~80ms）才能让推送时刻落到最近一次检测，
# 实测 120ms 仍有一半快照在按速度外推；0 关闭（退回外推模式）。
try:
    SYNC_BUFFER_SEC = max(0.0, min(0.5, float(os.environ.get(
        "CCTV_SYNC_BUFFER_MS", "150") or 0) / 1000.0))
except ValueError:
    SYNC_BUFFER_SEC = 0.0


def _detect_big_cpus() -> set:
    """按 cpu_capacity 识别 big.LITTLE 大核；同构平台或读取失败返回空集合。"""
    caps = {}
    try:
        for n in os.listdir("/sys/devices/system/cpu"):
            if not n.startswith("cpu") or not n[3:].isdigit():
                continue
            try:
                with open(f"/sys/devices/system/cpu/{n}/cpu_capacity") as f:
                    caps[int(n[3:])] = int(f.read().strip())
            except Exception:
                pass
    except Exception:
        return set()
    mx = max(caps.values()) if caps else 0
    big = {i for i, c in caps.items() if mx > 0 and c * 5 >= mx * 4}
    return big if 0 < len(big) < len(caps) else set()


_BIG_CPUS = _detect_big_cpus()


def _pin_current_thread_big() -> None:
    """把关键线程绑到大核并提高调度优先级，减少跨核迁移与普通线程抢占的抖动。"""
    tid = threading.get_native_id()
    if _BIG_CPUS:
        try:
            os.sched_setaffinity(tid, _BIG_CPUS)
        except Exception:
            pass
    # 检测/送检线程：nice -10（需 root，失败静默）。相比 SCHED_FIFO 不会在异常
    # 死循环时饿死同进程的 HTTP/OCR 线程，但让结果就绪时调度器优先唤醒本线程
    try:
        if hasattr(os, "setpriority"):
            os.setpriority(os.PRIO_PROCESS, tid, -10)
    except Exception:
        pass


def _signed_box_edge_dxy(gray: np.ndarray, box, scale: float = 1.0):
    """框四边相对图像梯度峰的有符号偏差 → 框整体位移估计 (dx, dy)，1080p 像素。

    与 measure_box_edge_offsets 同一套边缘峰值检测，但保留符号并按左右/上下两侧
    配对：用来把框偏移折算成沿运动方向的时间误差（判断框画在车前面还是后面）。
    """
    try:
        x, y, w, h = (float(v) for v in box[:4])
    except Exception:
        return None
    H, W = gray.shape[:2]
    if w < 14.0 or h < 14.0 or x <= 1.0 or y <= 1.0 \
            or x + w >= W - 2.0 or y + h >= H - 2.0:
        return None
    mx = max(4, int(round(w * 0.16)))
    my = max(4, int(round(h * 0.16)))
    x0 = max(0, int(round(x)) - mx)
    x1 = min(W, int(round(x + w)) + mx + 1)
    y0 = max(0, int(round(y)) - my)
    y1 = min(H, int(round(y + h)) + my + 1)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    ry0 = max(0, int(round(y + h * 0.2)) - y0)
    ry1 = min(patch.shape[0], int(round(y + h * 0.8)) - y0)
    rx0 = max(0, int(round(x + w * 0.2)) - x0)
    rx1 = min(patch.shape[1], int(round(x + w * 0.8)) - x0)
    if ry1 - ry0 < 4 or rx1 - rx0 < 4:
        return None
    col_prof = np.abs(gx[ry0:ry1, :]).mean(axis=0)
    row_prof = np.abs(gy[:, rx0:rx1]).mean(axis=1)
    bx = max(2, int(round(w * 0.10)))
    by = max(2, int(round(h * 0.10)))
    l = _edge_peak_offset(col_prof, x - x0, bx)
    r = _edge_peak_offset(col_prof, x + w - x0, bx)
    t = _edge_peak_offset(row_prof, y - y0, by)
    b = _edge_peak_offset(row_prof, y + h - y0, by)
    if l is None or r is None or t is None or b is None:
        return None
    return (-0.5 * (l + r) * scale, -0.5 * (t + b) * scale)


def available() -> bool:
    return av is not None


def _annexb_from_avcc(extradata: bytes) -> bytes:
    """把 avcC 的 SPS/PPS 转成 Annex-B，关键帧前补上。"""
    out = b""
    try:
        pos = 6  # 1 版本 + 3 profile/compat/level + 1 长度位宽 + 1 SPS 数量
        for _ in range(extradata[5] & 0x1F):
            length = int.from_bytes(extradata[pos:pos + 2], "big")
            pos += 2
            out += b"\x00\x00\x00\x01" + extradata[pos:pos + length]
            pos += length
        num_pps = extradata[pos]
        pos += 1
        for _ in range(num_pps):
            length = int.from_bytes(extradata[pos:pos + 2], "big")
            pos += 2
            out += b"\x00\x00\x00\x01" + extradata[pos:pos + length]
            pos += length
    except Exception:
        return b""
    return out


def _codec_string(extradata: bytes) -> str:
    if extradata and extradata[0] == 1 and len(extradata) >= 4:
        return f"avc1.{extradata[1]:02X}{extradata[2]:02X}{extradata[3]:02X}"
    return "avc1.42E01E"


def _av1_codec_string(height: int) -> str:
    """按分辨率兜底给 AV1 WebCodecs codec 串（Main profile 0，8bit，Main tier）。"""
    if height >= 2160:
        level = "13"
    elif height >= 1440:
        level = "12"
    elif height >= 1080:
        level = "08"
    else:
        level = "04"
    return f"av01.0.{level}M.08"


def _crop_roi_yuv420p(vf, bbox):
    """从 yuv420p AV 帧直接裁出车辆区域并转 BGR，避免整帧转换。

    按 extract_region 相同的边距裁剪，但只读 Y/U/V 平面里 ROI 对应的切片，
    拼成一块 yuv420p 后交给 cv2 转 BGR。板端实测 PyAV swscale 每块 ROI
    需 2.6~3.8ms（还要构造 AV 帧），cv2 仅 0.16~0.83ms，像素差 ≤3（多为 0~1），
    对 OCR 精度无影响（E2E 回归见 OPTIMIZATION.md）。
    返回 (crop, (x0, y0))；ROI 太小时返回 (None, (0, 0))。
    """
    x, y, w, h = (int(v) for v in bbox)
    fw, fh = vf.width, vf.height
    pad_x = int(w * 0.10)
    pad_y = int(h * 0.12)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(fw, x + w + pad_x)
    y1 = min(fh, y + h + pad_y)
    # yuv420p 要求宽高为偶数，向外对齐 1 像素，不影响内容
    x0 &= ~1
    y0 &= ~1
    x1 &= ~1
    y1 &= ~1
    rw, rh = x1 - x0, y1 - y0
    if rw < 12 or rh < 12:
        return None, (0, 0)
    planes = vf.planes
    yp = planes[0]
    y_plane = np.frombuffer(yp, dtype=np.uint8).reshape(yp.height, yp.line_size)
    cw, ch = rw // 2, rh // 2
    cx0, cy0 = x0 // 2, y0 // 2
    # 连续内存布局：Y 平面后紧跟 U、V 平面（I420 = yuv420p）
    out = np.empty((rh * 3 // 2, rw), dtype=np.uint8)
    out[:rh] = y_plane[y0:y1, x0:x1]
    flat = out.reshape(-1)
    for idx, base in ((1, rh * rw), (2, rh * rw + ch * cw)):
        p = planes[idx]
        uv = np.frombuffer(p, dtype=np.uint8).reshape(p.height, p.line_size)
        flat[base:base + ch * cw].reshape(ch, cw)[:] = uv[cy0:cy0 + ch, cx0:cx0 + cw]
    crop = cv2.cvtColor(out, cv2.COLOR_YUV2BGR_I420)
    return crop, (x0, y0)


def _crop_roi_fd(info: dict, bbox):
    """从零拷贝抓到的 NV12 dma-buf 帧直接经 RGA 裁出车辆区域并转 BGR。

    边距与 _crop_roi_yuv420p 一致（x±10%、y±12%），坐标按 NV12 要求向外偶数对齐。
    返回 (crop, (x0, y0))；原生模块不可用或 RGA 失败返回 (None, (0, 0))，由调用方回退。
    """
    from . import plate as plate_mod
    x, y, w, h = (int(v) for v in bbox)
    fw, fh = int(info["w"]), int(info["h"])
    pad_x = int(w * 0.10)
    pad_y = int(h * 0.12)
    x0 = max(0, x - pad_x) & ~1
    y0 = max(0, y - pad_y) & ~1
    x1 = min(fw, x + w + pad_x)
    y1 = min(fh, y + h + pad_y)
    x1 = min(fw, (x1 + 1) & ~1)
    y1 = min(fh, (y1 + 1) & ~1)
    rw, rh = x1 - x0, y1 - y0
    if rw < 12 or rh < 12:
        return None, (0, 0)
    crop = plate_mod._rga_crop_nv12_bgr(info["fd"], fw, fh, x0, y0, rw, rh)
    if crop is None or getattr(crop, "size", 0) == 0:
        return None, (0, 0)
    return crop, (x0, y0)


def _frame_to_bgr(frame, width: int, height: int) -> np.ndarray:
    """把解码帧缩放到 width×height 的 bgr24。

    4K 硬解帧（is_hw_owned，drm_prime）直接 reformat(width, height, bgr24) 会由
    swscale 做整帧色彩转换，板端实测 30~38ms；改为先按原像素格式（nv12）下载
    （~7ms），再用 OpenCV 对 Y/UV 平面分别 INTER_LINEAR 缩放并转 BGR（~4ms）。
    软解帧或其它格式回退原来的 reformat。
    """
    try:
        if frame.format.name == "drm_prime" and frame.sw_format.name == "nv12":
            sf = frame.reformat(format="nv12")
            w, h = sf.width, sf.height
            planes = sf.planes
            yp = planes[0]
            Y = np.frombuffer(yp, dtype=np.uint8).reshape(yp.height, yp.line_size)[:, :w]
            up = planes[1]
            UV = np.frombuffer(up, dtype=np.uint8).reshape(up.height, up.line_size)[:, :w]
            UV = UV.reshape(h // 2, w // 2, 2)
            ysmall = cv2.resize(Y, (width, height), interpolation=cv2.INTER_LINEAR)
            uvsmall = cv2.resize(UV, (width // 2, height // 2), interpolation=cv2.INTER_LINEAR)
            yuv = np.empty((height * 3 // 2, width), dtype=np.uint8)
            yuv[:height] = ysmall
            yuv[height:].reshape(height // 2, width // 2, 2)[:] = uvsmall
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
    except Exception as exc:
        log.debug("nv12 快速缩放失败，回退 reformat: %s", exc)
    small = frame.reformat(width=width, height=height, format="bgr24")
    return small.to_ndarray()


def _ocr_retry_interval(track) -> float:
    """同一辆车两次 OCR 的最小间隔：连续失败越多间隔越长（线性退避）。"""
    attempts = max(0, int(getattr(track, "ocr_attempts", 0) or 0))
    factor = 1.0 + OCR_RETRY_BACKOFF * min(attempts, OCR_RETRY_BACKOFF_MAX)
    return OCR_RETRY_SEC * factor


class _FrameWait:
    """等待一张内容时间接近 target_ts 的 4K 解码帧（4K 硬解有 ~0.3s 流水延迟）。"""

    def __init__(self, target_ts: float):
        self.target_ts = float(target_ts)
        self.created = time.time()
        self.frame_ts: float | None = None
        self.frame = None
        self.event = threading.Event()

    def fulfill(self, fts: float, frame) -> None:
        if self.frame is None:
            self.frame_ts = float(fts)
            self.frame = frame
            self.event.set()

    def cancel(self) -> None:
        self.event.set()

    def wait(self, timeout: float = 0.8):
        if not self.event.wait(timeout):
            return None, None
        return self.frame, self.frame_ts


class RelayPipeline(threading.Thread):
    def __init__(self, source: str, source_type: str, conf: float = 0.42,
                 quality: str = "auto"):
        super().__init__(daemon=True, name="relay")
        self.source = source
        self.source_type = source_type  # file | rtsp | web
        self.conf = conf
        self.quality = quality
        self.stop_event = threading.Event()
        self._final_message = "已停止"
        self._start_ts = time.time()

        self._src_w = 0
        self._src_h = 0
        self._cfg: dict = {}
        self._fps = 30.0
        # 实际送进检测模型的视频源参数（双流时为低清检测流，否则为主码流）
        self._det_fps = 0.0
        self._det_w = 0
        self._det_h = 0
        self._annexb_head = b""
        # 源编码名（h264 / hevc / vp9）与浏览器 WebCodecs 用的 codec 串（如 vp09.00.51.08）
        self._codec_name = ""
        self._src_vcodec = ""

        self._packets: queue.Queue = queue.Queue(maxsize=60)
        self._latest: tuple[float, np.ndarray] | None = None
        self._cond = threading.Condition()
        # 从关键帧开始解码，否则第一帧就缺参考帧
        self._need_key = True
        # 检测解码优先走 RKMPP 硬解；硬解解码异常后置 True 回退 PyAV 软解
        self._hw_decode_failed = False
        # 低分辨率检测流地址与开关：_dual_active 为 True 时检测解这路流，
        # _relay_loop 不再把主码流包喂给检测解码队列（失败自动回退主码流）
        self._det_url = ""
        self._dual_active = False
        # 车牌识别需要原始分辨率像素，单独保留最近一帧以及与被检测帧对齐的那一帧
        self._frame_lock = threading.Lock()
        self._last_frame = None
        self._detect_av = None
        # 原生引擎快照串行化：OCR 抓图与低频运动估计共用同一路快照请求
        self._snap_lock = threading.Lock()
        self._motion = None
        self._motion_thread: threading.Thread | None = None
        # 4K 主码流连续硬解（仅用于 OCR 高清裁剪）：显示流透传不解码，
        # 检测走低清双流时单独硬解主码流，给车牌 OCR 提供 4K ROI 裁图
        self._ocr4k_active = False
        self._ocr4k_q: queue.Queue = queue.Queue(maxsize=12)
        self._ocr4k_need_key = True
        self._ocr4k_lock = threading.Lock()
        self._ocr4k_latest = None  # (ts, av.VideoFrame)
        self._ocr4k_thread: threading.Thread | None = None
        self._ocr4k_hits = 0
        self._ocr4k_misses = 0
        self._ocr4k_decoded = 0
        self._ocr4k_dropped = 0
        self._ocr4k_waiters: list[_FrameWait] = []

        self._decode_thread: threading.Thread | None = None
        self._detect_thread: threading.Thread | None = None
        self._detector = None
        self._plate = None
        self._ocr_next = 0.0
        self._ocr_reloc_next = 0.0
        self._ocr_spread_at = 0.0  # 上一帧还有 OCR 待排任务时，下一帧继续（每帧配额 1 辆）
        self._detect_busy = False
        self._cur_fps = 0.0

        # 检测难例样本后台上报：4K 关键帧抓图 / 重检 / 上传都在独立线程里做，
        # 检测热路径只把最新一帧的检测结果放进邮箱，不等待抓图，保证检测帧率
        self._det_req_lock = threading.Lock()
        self._det_evt = threading.Event()
        self._det_req = None
        self._det_submit_at = 0.0
        self._det_reporter: threading.Thread | None = None

        # 主码流高清（如 4K）关键帧按需抓取：上报标注样本时等下一个主码流关键帧，
        # 用 RKMPP 硬解一帧原分辨率画面；平时主码流只透传给浏览器不解码
        self._hi_codec = ""
        self._hi_extradata = b""
        self._hi_mode = ""
        self._hi_head = b""
        self._hi_enabled = False
        self._hi_batch_pkts = 14
        self._hi_lock = threading.Lock()
        self._hi_evt_req = threading.Event()
        self._hi_evt_batch = threading.Event()
        self._hi_collecting = False
        self._hi_batch: list = []
        # 检测样本与车牌样本共用一个 4K 抓图请求队列：同一时刻只允许一个线程等待关键帧
        self._hi_capture_lock = threading.Lock()
        # 车牌（rec / pdet）样本后台上报：在 4K 高清帧上重裁车辆并重跑车牌定位/识别，
        # 走独立线程避免等待关键帧（可达数秒）阻塞车牌 OCR 主流程
        self._plate_sample_q: queue.Queue = queue.Queue(maxsize=4)
        self._plate_reporter: threading.Thread | None = None
        self._plate_capture_at = 0.0  # 最近一次车牌样本高清抓图时刻（节流用）

        # 资源策略（run() 里按 detector 的实际推理设备从 hardware.policy() 取）：
        # 轻量化 OCR（关闭 TTA/分带）、OCR 间隔/批量、双流检测、cv2 线程数都随设备档位变
        self._policy: dict = {}
        self._light_ocr = False
        self._ocr_gap = 2.0
        self._ocr_gap_base = 2.0
        self._ocr_batch = OCR_BATCH
        self._adapt_at = 0.0
        # 最近一次推送检测结果时，码流里已经排到哪一帧（秒）。前端显示的那一帧
        # 一定不晚于它，检测结果按这个时刻外推才不会跑到车前面。
        self._last_detect_ts = 0.0
        self._prev_push_ts = 0.0
        # 解复用线程刚发出的包时间戳：检测结果要外推到这里，前端才不用再补一大段
        self._stream_ts = 0.0
        # 最近一次推送坐标的墙钟时刻：检测线程每帧都会推，解复用线程的定期推送
        # 在检测正常时不再重复执行，避免 12Hz 的全轨迹快照额外抢 GIL
        self._last_push_at = 0.0
        self._last_push_target = 0.0
        # PTS → 挂钟时间轴的换算基准 (pts_base_sec, t_base)。B 帧流按 PTS 给帧
        # 打显示时间戳，解复用线程写、解码线程读，见 _relay_loop / _decode_loop。
        self._pts_origin: tuple[float, float] | None = None
        self._tracker = None

        # 诊断统计（/api/status 暴露，排查「检测 0 FPS」看卡在哪一环）
        self._stat_demux = 0       # 已解复用的包数
        self._stat_key = 0         # 关键帧包数
        self._stat_fed = 0         # 交给检测解码队列的包数
        self._stat_frames = 0      # 检测解码出帧数
        self._stat_dec_err = 0     # 解码异常次数
        self._stat_dec_err_msg = ""
        self._stat_fmt_err = 0     # 缩放转 BGR 失败次数
        self._stat_fmt_err_msg = ""
        self._stat_det_err = 0     # 检测循环异常次数
        self._stat_det_err_msg = ""
        self._detect_stage = ""    # 最近一次检测所处阶段（排查卡死用）
        self._dec_mode = ""        # rkmpp / soft
        self._det_has_b = 0        # 检测流是否含 B 帧（1=有重排延迟）
        self._dec_logged = False
        # 远景检测（远景 ROI 裁切 / 大模型定期补检）：配置来自 models/rknn/far.json
        self._far_cfg: dict | None = None
        self._far_next = 0.0
        self._stat_far_pass = 0
        self._stat_far_det = 0
        self._stat_far_err = 0
        self._stat_far_err_msg = ""
        # 检测循环实际处理帧数（含远景补检），用于计算真实吞吐
        self._stat_det_loops = 0
        # 原生零拷贝检测管线（MPP→RGA→RKNN 双缓冲→C++ 后处理）：板端 .so 就绪时启用
        self._fast = None
        self._fast_cfg: dict | None = None
        self._fast_route: dict | None = None
        self._fast_w = 0
        self._fast_h = 0
        self._fast_failed = False
        self._fast_error = ""
        # 原生引擎当前加载的模型 sha：模型热替换后与 detector.weight_sha 不一致时重建引擎
        self._fast_sha = ""
        self._fast_rebuilding = False
        # 流程耗时（/api/status.pipeline_timing）：送检时间戳→取到结果的实际延迟，
        # 以及 Python 侧各阶段耗时 EMA，供前端卡片栏显示整条链路
        self._feed_wall: dict[int, float] = {}
        self._timing: dict[str, float] = {}
        # 流程耗时的滑动窗口（最近 120 帧），用于计算 p95 与抖动
        self._timing_win: dict[str, deque] = {}
        # 原生引擎 C++ 各段累计统计的上次快照，用于差分还原每帧样本
        self._cpp_prev: dict[str, tuple[int, float]] = {}
        self._dbg_tracks = 0
        # 自动校准：在线监测框贴合/滞后/抖动并自优化跟踪与显示平滑参数
        _at_env = os.environ.get("CCTV_AUTOTUNE", "").strip()
        if _at_env:
            _at_on = _at_env.lower() not in ("0", "off", "false", "no")
        else:
            try:
                from . import device_plan

                _at_on = bool(device_plan.runtime_value("autotune", True))
            except Exception:
                _at_on = True
        self._autotuner = AutoTuner(on_apply=self._apply_autotune, enabled=_at_on)
        self._at_thread: threading.Thread | None = None
        self._at_next_edge = 0.0
        self._at_edge_diag: dict = {"try": 0, "snap": 0, "boxes": 0, "offs": 0,
                                    "fit": 0, "err": ""}

    # ---------- 生命周期 ----------
    def stop(self):
        self.stop_event.set()
        with self._cond:  # 唤醒等在最新帧上的检测线程，让它立即看到停止标志
            self._cond.notify_all()
        if self._plate is not None:
            self._plate.stop()

    def run(self):
        # 解复用/送检线程绑大核，避免送包节拍被小核/后台任务抢占
        _pin_current_thread_big()
        if _BIG_CPUS:
            log.info("关键线程绑定大核: %s", sorted(_BIG_CPUS))
        self._start_ts = time.time()
        state.set_status(
            running=True, source=self.source, source_type=self.source_type,
            message="模型加载中...", error="", fps=0.0, detect_fps=0.0,
            started_at=self._start_ts, elapsed=0.0,
        )
        try:
            detector = get_detector()
            self._detector = detector
            self._apply_resource_policy(detector)
            self._apply_far_config(detector)
            self._apply_fastdet(detector)
            state.set_status(device=getattr(detector, "device_label", ""), message="正在分析")
            self._plate = PlateWorker(sample_sink=self._queue_plate_sample)
            self._plate.start()
            state.set_status(message="模型加载中...")
            warmup(block=True)

            container, stream, mode = self._open()
            self._decode_thread = threading.Thread(
                target=self._decode_loop, daemon=True, name="relay-decode")
            self._decode_thread.start()
            self._detect_thread = threading.Thread(
                target=self._detect_loop, args=(detector,), daemon=True, name="relay-detect")
            self._detect_thread.start()
            self._at_thread = threading.Thread(
                target=self._autotune_loop, daemon=True, name="autotune")
            self._at_thread.start()
            if self._ocr4k_active:
                self._ocr4k_thread = threading.Thread(
                    target=self._ocr4k_loop, daemon=True, name="ocr4k-decode")
                self._ocr4k_thread.start()

            self._relay_loop(container, stream, mode)
            self._final_message = "视频分析完成"
        except Exception as exc:
            log.exception("GPU 中继管线异常")
            state.set_status(message="分析异常", error=str(exc))
            self._final_message = "分析异常"
        finally:
            self.stop_event.set()
            if self._plate is not None:
                self._plate.stop()
            for th in (self._decode_thread, self._detect_thread, self._motion_thread,
                       self._ocr4k_thread, self._at_thread):
                if th is not None and th.is_alive():
                    th.join(timeout=2)
            self._release_fastdet()
            state.set_status(running=False, message=self._final_message,
                             elapsed=round(time.time() - self._start_ts, 1))

    def _apply_resource_policy(self, detector) -> None:
        """按当前设备硬件档位装配资源策略（单源：app/hardware.py::policy）。"""
        try:
            from . import hardware
            dev = str(getattr(detector, "device", "") or "")
            self._policy = hardware.policy(dev)
            self._light_ocr = bool(self._policy.get("light_ocr"))
            self._ocr_gap = float(self._policy.get("ocr_gap") or 2.0)
            self._ocr_gap_base = self._ocr_gap
            self._ocr_batch = int(self._policy.get("ocr_batch") or OCR_BATCH)
            th = int(self._policy.get("cv2_threads") or 0)
            if th > 0:
                try:
                    cv2.setNumThreads(th)
                except Exception:
                    pass
            log.info(
                "设备资源策略: tier=%s profile=%s backend=%s device=%s dual_stream=%s "
                "detect_quality=%s light_ocr=%s ocr_gap=%.1fs ocr_batch=%d cv2_threads=%s",
                self._policy.get("tier"), self._policy.get("profile") or "-",
                self._policy.get("backend") or "-", self._policy.get("device"),
                bool(self._policy.get("dual_stream")),
                self._policy.get("detect_quality") or "-",
                self._light_ocr, self._ocr_gap, self._ocr_batch,
                int(self._policy.get("cv2_threads") or 0) or "默认",
            )
        except Exception as exc:
            log.debug("设备资源策略初始化失败，使用默认值: %s", exc)

    def _apply_far_config(self, detector) -> None:
        """装配远景检测（远景 ROI 裁切 / 大模型定期补检）：读 models/rknn/far.json。

        配置示例（文件不存在或 mode=off 则关闭，保持原行为）：
          {"mode":"roi","model":"far/y11n_640_int8.rknn","imgsz":640,
           "roi":[0.5,0.55,0.5,0.5],"interval":0.12}
        mode=roi 时只在原始检测帧的远景 ROI 上每 interval 秒跑一次远景模型，
        mode=full 时在整帧上跑；模型的检测框换算回源帧坐标后并入同一帧的检测结果。
        """
        self._far_cfg = None
        self._far_next = 0.0
        try:
            from .detector import FAR_CONFIG_PATH
            if not hasattr(detector, "set_far_config"):
                return
            if not FAR_CONFIG_PATH.is_file():
                detector.set_far_config(None)
                return
            raw = json.loads(FAR_CONFIG_PATH.read_text(encoding="utf-8") or "{}")
            mode = str(raw.get("mode") or "").strip().lower()
            if mode not in ("roi", "full"):
                detector.set_far_config(None)
                log.info("远景检测未启用（far.json mode=%s）", mode or "-")
                return
            model = str(raw.get("model") or "").strip()
            path = Path(model)
            if not path.is_absolute():
                path = (FAR_CONFIG_PATH.parent / path).resolve()
            cfg = {
                "mode": mode,
                "path": str(path),
                "imgsz": int(raw.get("imgsz") or 640),
                "roi": raw.get("roi") or [0.5, 0.55, 0.5, 0.5],
                "interval": max(0.01, float(raw.get("interval") or 1.0)),
            }
            if not detector.set_far_config(cfg):
                log.warning("远景检测未启用: %s", getattr(detector, "far_error", "") or "模型不可用")
                return
            self._far_cfg = cfg
            log.info("远景检测已启用: mode=%s model=%s imgsz=%d roi=%s interval=%.2fs",
                     mode, Path(path).name, cfg["imgsz"], cfg["roi"], cfg["interval"])
        except Exception as exc:
            log.warning("远景检测配置读取失败: %s", exc)

    def _apply_fastdet(self, detector) -> None:
        """按 hardware.route() 装配统一检测后端（Rockchip NPU 走原生零拷贝引擎）。

        真正创建引擎要等解码线程拿到检测流尺寸（_fast_init）。条件不满足
        （非 rockchip_npu 档位/RKNN 模型不可用/库未编译）时保持原 PyAV + Python 路径。
        """
        try:
            from . import fastdet, hardware
            if not fastdet.available():
                log.info("原生零拷贝检测管线未启用（库不存在或已禁用: %s）", fastdet.so_path())
                return
            if getattr(detector, "_edge_kind", "") != "rknn":
                log.info("原生零拷贝检测管线未启用：当前检测模型不是 RKNN")
                return
            route = hardware.route(str(getattr(detector, "device", "") or ""))
            if str(route.get("backend") or "") != "rockchip_npu":
                log.info("检测后端路由: profile=%s backend=%s（非 Rockchip NPU）",
                         route.get("profile"), route.get("backend"))
                return
            model = str(getattr(detector, "model_path", "") or "")
            if not model or not Path(model).is_file():
                log.info("原生零拷贝检测管线未启用：缺少 .rknn 模型文件")
                return
            self._fast_route = route
            self._fast_cfg = {
                "model": model,
                "conf": float(self.conf),
                "crop": self._fast_crop_cfg(),
                "npu_cores": max(1, int(route.get("npu_cores") or 1)),
                "profile": str(route.get("profile") or ""),
            }
            log.info("原生零拷贝检测管线待命: profile=%s cores=%d model=%s crop=%s",
                     self._fast_cfg["profile"] or "-", self._fast_cfg["npu_cores"],
                     Path(model).name, self._fast_cfg["crop"] or "全帧")
        except Exception as exc:
            self._fast_error = f"{type(exc).__name__}: {exc}"
            log.warning("原生零拷贝检测管线准备失败: %s", exc)

    @staticmethod
    def _fast_crop_cfg():
        """可选的 1:1 局部裁剪 ROI：models/rknn/fastdet.json {"roi":[x,y,w,h]}（归一化）。"""
        try:
            from .detector import FAR_CONFIG_PATH
            p = FAR_CONFIG_PATH.parent / "fastdet.json"
            if not p.is_file():
                return None
            raw = json.loads(p.read_text(encoding="utf-8") or "{}")
            roi = raw.get("roi") or raw.get("crop")
            if not roi or len(roi) != 4:
                return None
            vals = [float(v) for v in roi]
            if max(vals) > 1.001 or vals[2] <= 0 or vals[3] <= 0:
                return None
            return vals
        except Exception:
            return None

    def _fast_init(self, detector, codec_name: str, det_w: int, det_h: int) -> None:
        """拿到检测流尺寸后创建原生引擎（只尝试一次，失败回退原路径）。"""
        if self._fast is not None or self._fast_failed or self._fast_cfg is None:
            return
        if not det_w or not det_h:
            return
        if codec_name not in ("h264", "vp9"):
            self._fast_failed = True
            self._fast_error = f"检测流编码 {codec_name or '-'} 非 H.264/VP9，跳过原生管线"
            log.info("原生零拷贝检测管线未启用：%s", self._fast_error)
            return
        try:
            from .det_backend import RockchipFastDetBackend
            crop = None
            roi = self._fast_cfg.get("crop")
            if roi:
                cx = max(0, int(round(roi[0] * det_w)) & ~1)
                cy = max(0, int(round(roi[1] * det_h)) & ~1)
                cw = max(2, int(round(roi[2] * det_w)) & ~1)
                ch = max(2, int(round(roi[3] * det_h)) & ~1)
                cw = min(cw, det_w - cx)
                ch = min(ch, det_h - cy)
                if cw >= 16 and ch >= 16:
                    crop = (cx, cy, cw, ch)
            names = getattr(detector, "_edge_names", None)
            backend = RockchipFastDetBackend(
                self._fast_cfg["model"], int(det_w), int(det_h),
                float(self._fast_cfg["conf"]), crop=crop,
                npu_cores=int(self._fast_cfg.get("npu_cores") or 1),
                profile=str(self._fast_cfg.get("profile") or ""), names=names,
                codec="vp9" if codec_name == "vp9" else "h264")
            self._fast = backend
            self._fast_w = int(det_w)
            self._fast_h = int(det_h)
            self._fast_error = ""
            self._fast_sha = str(getattr(detector, "weight_sha", "") or "")
            log.info("原生零拷贝检测管线已启用: profile=%s cores=%d 检测流 %dx%d crop=%s",
                     backend.profile or "-", int(self._fast_cfg.get("npu_cores") or 1),
                     det_w, det_h, crop or "全帧")
        except Exception as exc:
            self._fast_failed = True
            self._fast_error = f"{type(exc).__name__}: {exc}"
            self._fast = None
            log.warning("原生零拷贝检测管线初始化失败，回退 Python 路径: %s", exc)

    def _release_fastdet(self) -> None:
        eng, self._fast = self._fast, None
        self._fast_sha = ""
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass

    def _reload_fast_if_needed(self, detector) -> None:
        """检测模型热替换后重建原生零拷贝引擎。

        云端热更新只替换 Python 侧 Detector 的 runner；原生引擎在创建时已把 .rknn
        加载进 NPU 上下文，不重建就会继续用开播时的旧模型（框偏移/抖动一直不消失），
        直到重新起流。重建期间置 _fast_rebuilding，让解码线程暂停送包。
        """
        if self._fast is None or self._fast_rebuilding:
            return
        cur_sha = str(getattr(detector, "weight_sha", "") or "")
        if not cur_sha or not self._fast_sha or cur_sha == self._fast_sha:
            return
        old_sha = self._fast_sha
        codec = str(self._codec_name or "h264")
        det_w, det_h = int(self._fast_w or 0), int(self._fast_h or 0)
        log.info("检测模型已热更新（%s -> %s），重建原生零拷贝检测管线…", old_sha, cur_sha)
        self._fast_rebuilding = True
        try:
            time.sleep(0.05)  # 等解码线程当前这次 push_frame 返回，避免关闭时仍在喂包
            self._release_fastdet()
            self._fast_failed = False
            self._fast_error = ""
            self._apply_fastdet(detector)
            self._fast_init(detector, codec, det_w, det_h)
        except Exception as exc:
            log.warning("重建原生零拷贝检测管线异常: %s", exc)
        finally:
            self._fast_rebuilding = False
        if self._fast is not None:
            log.info("原生零拷贝检测管线已切换到新模型（sha %s）", self._fast_sha or cur_sha)
        else:
            log.warning("原生零拷贝检测管线未恢复，暂用 Python 检测路径: %s",
                        self._fast_error or "未知错误")

    def fast_info(self) -> dict:
        info = {"enabled": self._fast is not None, "error": self._fast_error,
                "det_w": self._fast_w, "det_h": self._fast_h,
                "route": self._fast_route or {}}
        eng = self._fast
        if eng is not None:
            try:
                info.update(eng.stats())
                info["backend"] = getattr(eng, "name", "")
                info["profile"] = getattr(eng, "profile", "")
            except Exception:
                pass
        return info

    # ---------- 自动校准：监测 + 参数闭环优化 ----------
    def _apply_autotune(self, params: dict) -> None:
        """把自动校准参数写到运行期可调位置（跟踪器常量/已有轨迹、推送外推、失活窗口）。"""
        global PUSH_EXTRAP_MAX_SEC, PUSH_VISIBLE_AGE
        try:
            q = params.get("kf_q_pos")
            r = params.get("kf_r_pos")
            tracker_mod.set_kf_params(q_pos=q, r_pos=r)
            trk = self._tracker
            if trk is not None and hasattr(trk, "apply_kf_params"):
                trk.apply_kf_params()
        except Exception:
            log.debug("自动校准应用 KF 参数失败", exc_info=True)
        try:
            pe = float(params.get("push_extrap_sec", PUSH_EXTRAP_MAX_SEC))
            PUSH_EXTRAP_MAX_SEC = max(0.04, min(0.30, pe))
            # 可见年龄窗口比外推上限只多留 30ms：到上限后框已冻结，多显示的时间
            # 全是停在原处的错框（原来 70ms 余量会让快车错位更久）
            PUSH_VISIBLE_AGE = max(0.12, PUSH_EXTRAP_MAX_SEC + 0.03)
        except Exception:
            log.debug("自动校准应用外推参数失败", exc_info=True)
        try:
            lh = params.get("lost_hide_sec")
            if lh is not None:
                tracker_mod.LOST_HIDE_SEC = max(0.04, min(0.40, float(lh)))
        except Exception:
            log.debug("自动校准应用失活窗口失败", exc_info=True)

    def autotune_info(self) -> dict:
        at = self._autotuner
        if at is None:
            return {"available": False, "enabled": False}
        info = at.status()
        info["edge_enabled"] = self._fast is not None
        info["edge_diag"] = dict(self._at_edge_diag)
        return info

    def autotune_control(self, enabled=None, reset: bool = False,
                         reoptimize: bool = False) -> dict:
        at = self._autotuner
        if at is None:
            return {"ok": False}
        res = at.control(enabled=enabled, reset=reset, reoptimize=reoptimize)
        log.info("自动校准控制: enabled=%s reset=%s reoptimize=%s -> state=%s",
                 enabled, reset, reoptimize, res.get("status", {}).get("state"))
        return res

    def autotune_report(self, display: dict) -> dict:
        at = self._autotuner
        if at is None:
            return {"ok": False}
        try:
            lag = float(display.get("lag_ms"))
            jit = float(display.get("jitter_px"))
            n = int(display.get("n") or 0)
        except Exception:
            return {"ok": False}
        if n > 0:
            at.record_display(lag, jit, n)
        return {"ok": True}

    def _autotune_edge_sample(self) -> None:
        """低频抓一帧检测帧快照，测量车辆框四边与图像梯度峰的偏差（边缘贴合度）。"""
        dg = self._at_edge_diag
        dg["try"] += 1
        dg["err"] = ""
        eng = self._fast
        trk = self._tracker
        if eng is None or trk is None:
            dg["err"] = "no_engine"
            return
        w, h = int(self._fast_w or 0), int(self._fast_h or 0)
        if w <= 0 or h <= 0 or self._src_w <= 0 or self._src_h <= 0:
            dg["err"] = "no_size"
            return
        deadline = time.time() + 0.2
        data = None
        pts = 0
        try:
            # 优先从环形缓存取最近帧（已有 30Hz NV12 缓存），避免按需快照再做一次 RGA 拷贝
            near = getattr(eng, "get_snapshot_near", None)
            if near is not None:
                snap = near(-1, 0)
                if snap is not None:
                    data, pts = snap
            if data is None:
                with self._snap_lock:
                    while not self.stop_event.is_set() and time.time() < deadline:
                        snap = eng.get_snapshot()
                        if snap is not None:
                            data, pts = snap
                            break
                        eng.request_snapshot()
                        time.sleep(0.003)
        except Exception as exc:
            dg["err"] = f"snap:{type(exc).__name__}"
            return
        if data is None or len(data) < w * h:
            dg["err"] = "snap_none"
            return
        dg["snap"] += 1
        snap_ts = float(pts) / 1000.0
        sx = w / float(self._src_w)
        sy = h / float(self._src_h)
        boxes = []
        n_tracks = 0
        try:
            tracks = list(trk.tracks.values())
        except Exception:
            tracks = []
        for t in tracks:
            try:
                if not (t.active and t.confirmed and t.cls in _VEHICLE_LIKE):
                    continue
                n_tracks += 1
                if abs(float(t.detect_ts) - snap_ts) > 0.2:
                    continue
                bx, by, bw, bh = t.bbox
                boxes.append((bx * sx, by * sy, bw * sx, bh * sy))
            except Exception:
                continue
        try:
            y = np.frombuffer(data, dtype=np.uint8, count=w * h).reshape(h, w)
        except Exception:
            dg["err"] = "reshape"
            return
        if boxes:
            dg["boxes"] += len(boxes)
            offs = measure_box_edge_offsets(y, boxes, scale=1920.0 / float(w))
            if offs:
                dg["offs"] += len(offs)
                self._autotuner.record_edge(offs)
        # 外推后的画面贴合（fit_ms）：把活动轨迹框按快照帧时刻外推（Tracker.at，含
        # 卡尔曼外推/光流/反向回推）后与同一帧图像边缘比对，沿运动方向折算时间误差。
        # 这是浏览器上实际看到的框位置，自动校准调 kf_q_pos/kf_r_pos 时用它兜底，
        # 避免只为降抖动把参数调偏、框整体落后/领先画面。
        fit_vals: list[float] = []
        try:
            fit_frames = 1920.0 / float(w)
            v_scale = 1920.0 / max(float(self._src_w or 1920), 1.0)
            max_ex = float(PUSH_EXTRAP_MAX_SEC)
            for t in tracks:
                if not (t.active and t.confirmed and t.cls in _VEHICLE_LIKE):
                    continue
                age = snap_ts - float(getattr(t, "detect_ts", 0.0) or 0.0)
                if age < -0.05 or age > 0.20:
                    continue
                vel = getattr(t, "vel", None) or (0.0, 0.0)
                vx = float(vel[0]) * v_scale
                vy = float(vel[1]) * v_scale
                sp = math.hypot(vx, vy)
                if sp < 60.0:
                    continue
                try:
                    eb = t.at(snap_ts, max_extrap=max_ex)[0]
                except Exception:
                    continue
                dxy = _signed_box_edge_dxy(
                    y, (eb[0] * sx, eb[1] * sy, eb[2] * sx, eb[3] * sy), fit_frames)
                if dxy is None:
                    continue
                dx, dy = dxy
                terr = (dx * vx + dy * vy) / (sp * sp) * 1000.0
                if math.isfinite(terr):
                    fit_vals.append(abs(terr))
            if fit_vals:
                dg["fit"] += len(fit_vals)
                self._autotuner.record_fit(fit_vals)
        except Exception:
            log.debug("外推贴合测量失败", exc_info=True)
        if not boxes and not fit_vals:
            dg["err"] = f"no_box(veh={n_tracks},snap_ts={snap_ts:.2f})"

    def _autotune_loop(self) -> None:
        """自动校准采样/推进线程：约每 0.3s 汇总一次指标，每 0.6s 测一次边缘/贴合。

        边缘与贴合指标以前 2s 才采一次，6s 评估窗口里常常只有 1~3 个样本，中位误差
        被单帧噪声主导；加密采样让每个窗口有足够样本，A/B 判断才稳定。
        """
        prev_tracker = None
        prev_q = None
        prev_ts = 0.0
        next_edge = 0.0
        edge_env = (os.environ.get("CCTV_AUTOTUNE_EDGE_SEC") or "").strip()
        while not self.stop_event.is_set():
            now = time.time()
            at = self._autotuner
            # 关闭自动校准（页面开关或 CCTV_AUTOTUNE=0）时不再做边缘/贴合取样与快照拷贝
            if not bool(getattr(at, "enabled", True)):
                prev_tracker = None
                prev_q = None
                prev_ts = 0.0
                self.stop_event.wait(0.5)
                continue
            try:
                trk = self._tracker
                if trk is not None and hasattr(trk, "quality_totals"):
                    if trk is not prev_tracker:
                        prev_tracker = trk
                        prev_q = None
                        prev_ts = now
                    cur = trk.quality_totals()
                    if prev_q is not None:
                        delta = {k: cur.get(k, 0) - prev_q.get(k, 0) for k in cur}
                        at.record_tracker(delta, now - prev_ts, now)
                    prev_q = cur
                    prev_ts = now
            except Exception:
                log.debug("自动校准采集轨迹指标失败", exc_info=True)
            if now >= next_edge:
                edge_sec = 0.6
                try:
                    if edge_env:
                        edge_sec = max(0.2, float(edge_env))
                    elif at.is_locked():
                        # 收敛锁定后只做低成本监测：采样周期放宽，减少后台 CPU/快照开销
                        edge_sec = 1.5
                except Exception:
                    edge_sec = 0.6
                next_edge = now + edge_sec
                try:
                    self._autotune_edge_sample()
                except Exception:
                    log.debug("自动校准边缘采样失败", exc_info=True)
            try:
                at.edge_expected = self._fast is not None
                at.tick(now)
            except Exception:
                log.debug("自动校准推进失败", exc_info=True)
            self.stop_event.wait(0.3)

    # ---------- 流程耗时统计（前端卡片栏） ----------
    def _push_win(self, key: str, v: float) -> None:
        dq = self._timing_win.get(key)
        if dq is None:
            dq = deque(maxlen=120)
            self._timing_win[key] = dq
        dq.append(float(v))

    def _ema_timing(self, key: str, ms: float, alpha: float = 0.2) -> None:
        try:
            v = float(ms)
        except Exception:
            return
        if v != v or v < 0.0 or v > 5000.0:
            return
        old = self._timing.get(key)
        self._timing[key] = v if old is None else old + (v - old) * alpha
        self._push_win(key, v)

    def _sample_cpp_stats(self, st) -> None:
        """把原生引擎「累计平均耗时」差分成每帧样本，纳入 p95/抖动窗口。

        st 可以是完整 stats() 字典（兼容旧扩展/其他后端），也可以是 C++
        sample_stats() 返回的 11 元组（顺序见 _CPP_SAMPLE_IDX），避免每帧建 dict。
        """
        if not st:
            return
        if isinstance(st, dict):
            getv = st.get
        else:
            seq = st
            _idx = _CPP_SAMPLE_IDX

            def getv(k):
                i = _idx.get(k)
                return seq[i] if i is not None and i < len(seq) else None
        groups = (
            ("frames", ("rga_ms", "wait_free_ms")),
            ("inferred", ("setio_ms", "run_ms", "get_ms", "post_ms")),
            # 解码耗时（跳过热身的累计均值）按样本数差分出逐帧样本，供 p95/抖动
            ("dec_n", ("dec_ms",)),
        )
        for cnt_key, names in groups:
            cnt = int(getv(cnt_key) or 0)
            vals = {}
            for name in names:
                avg = float(getv(name) or 0.0)
                prev = self._cpp_prev.get(name)
                self._cpp_prev[name] = (cnt, avg)
                if prev is not None and cnt > prev[0]:
                    dc = cnt - prev[0]
                    if 1 <= dc <= 20:
                        d = (cnt * avg - prev[0] * prev[1]) / dc
                        if 0.0 <= d <= 5000.0:
                            vals[name] = d
                            self._push_win(name, d)
            if cnt_key == "inferred" and all(
                    k in vals for k in ("setio_ms", "run_ms", "get_ms")):
                self._push_win("infer_ms",
                               vals["setio_ms"] + vals["run_ms"] + vals["get_ms"])

    def _win_stat(self, key: str):
        """滑动窗口的均值 / p95 / 抖动(标准差)，无样本返回 None。"""
        dq = self._timing_win.get(key)
        if not dq:
            return None
        vs = list(dq)
        mean = sum(vs) / len(vs)
        sv = sorted(vs)
        p95 = sv[min(len(sv) - 1, int(len(sv) * 0.95))]
        std = statistics.pstdev(vs) if len(vs) > 1 else 0.0
        return round(mean, 2), round(p95, 2), round(std, 2)

    def _mark_feed(self, pts_ms: int) -> None:
        """记录送入原生解码的显示时刻，用于算「送检→取到检测结果」的实际延迟。"""
        key = int(pts_ms)
        if len(self._feed_wall) > 480:
            for k in sorted(self._feed_wall)[:240]:
                self._feed_wall.pop(k, None)
        self._feed_wall[key] = time.time()

    def det_source_info(self) -> dict:
        """检测视频源与模型输入参数（左侧「检测视频源」展示）。"""
        fast = {}
        if self._fast is not None:
            try:
                fast = self._fast.stats() or {}
            except Exception:
                fast = {}
        det = getattr(self._detector, "input_hw", None) or ()
        mw = int(fast.get("in_w") or (det[1] if len(det) == 2 else 0) or 0)
        mh = int(fast.get("in_h") or (det[0] if len(det) == 2 else 0) or 0)
        w = int(fast.get("det_w") or self._det_w or self._src_w or 0)
        h = int(fast.get("det_h") or self._det_h or self._src_h or 0)
        return {
            "width": w,
            "height": h,
            "fps": round(float(self._det_fps or self._fps or 0.0), 1),
            "model_w": mw,
            "model_h": mh,
            "stream": "detect" if self._dual_active else "main",
        }

    @staticmethod
    def _stat_fields(ws) -> dict:
        if ws is None:
            return {"ms": None, "p95": None, "jitter": None}
        mean, p95, jit = ws
        return {"ms": mean, "p95": p95, "jitter": jit}

    def _stat_or_fallback(self, key: str, fallback=None) -> dict:
        ws = self._win_stat(key)
        if ws is not None:
            return self._stat_fields(ws)
        if fallback is not None and float(fallback) > 0:
            return {"ms": round(float(fallback), 2), "p95": None, "jitter": None}
        return {"ms": None, "p95": None, "jitter": None}

    def timing_info(self) -> dict:
        """整条检测链路的各段耗时（含滑动窗口 p95 / 抖动）。"""
        fast = {}
        if self._fast is not None:
            try:
                fast = self._fast.stats() or {}
            except Exception:
                fast = {}
        t = self._timing
        stages = []
        infer_stage = None
        if fast.get("inferred"):
            rga_fb = float(fast.get("rga_ms") or 0.0)
            infer_fb = (float(fast.get("setio_ms") or 0.0) + float(fast.get("run_ms") or 0.0)
                        + float(fast.get("get_ms") or 0.0))
            post_fb = float(fast.get("post_ms") or 0.0)
            # 送检→解码出帧：C++ 实测的 MPP 解码/重排耗时；与 engine_ms 的剩余差额
            # 是结果排队/等 Python 来取的时间（Python 消费慢会直接体现在这一段）
            eng = self._win_stat("engine_ms")
            rga_s = self._stat_or_fallback("rga_ms", rga_fb)
            infer_s = self._stat_or_fallback("infer_ms", infer_fb)
            post_s = self._stat_or_fallback("post_ms", post_fb)
            dec_fb = float(fast.get("dec_ms") or 0.0)
            dec_s = self._stat_or_fallback("dec_ms", dec_fb)
            if eng is not None:
                em, ep, ej = eng
                eng_s = {"ms": round(em, 2), "p95": round(ep, 2), "jitter": round(ej, 2)}
                # 优先用 C++ 记录的「结果入队时刻 → Python 取到」真实等待样本；
                # 旧版用 engine_p95 - 各段均值会混入解码/推理/RGA 的尾部方差，虚高十几毫秒
                pk = self._win_stat("pick_wait_ms")
                if pk is not None:
                    wait_s = self._stat_fields(pk)
                else:
                    dv = dec_s["ms"] or dec_fb
                    rv = rga_s["ms"] or rga_fb
                    iv = infer_s["ms"] or infer_fb
                    pv = post_s["ms"] or post_fb
                    wait_s = {
                        "ms": round(max(0.0, em - (dv + rv + iv + pv)), 2),
                        "p95": round(max(0.0, ep - (dv + rv + iv + pv)), 2),
                        "jitter": round(ej, 2),
                    }
            else:
                wait_s = {"ms": None, "p95": None, "jitter": None}
                eng_s = self._stat_or_fallback("engine_ms")
            stages.append({"from": "码流送检", "to": "解码出帧",
                           "note": "MPP 解码/重排", **dec_s})
            stages.append({"from": "解码出帧", "to": "RGA 缩放", **rga_s})
            infer_stage = {"from": "模型输入就绪", "to": "AI 推理完成",
                           "note": "绑定输入+推理执行+取输出", **infer_s}
            stages.append(infer_stage)
            stages.append({"from": "推理输出", "to": "检测框后处理", **post_s})
            stages.append({"from": "后处理完成", "to": "结果取回",
                           "note": "C++ 结果入队 → 主循环取回（等待/消费）", **wait_s})
        else:
            det_ms = float(getattr(self._detector, "last_infer_ms", 0.0) or 0.0)
            infer_stage = {"from": "检测帧", "to": "AI 推理",
                           **self._stat_or_fallback("infer_ms", det_ms)}
            stages.append(infer_stage)
            infer_s = self._stat_or_fallback("infer_ms", det_ms)
            eng_s = infer_s
        # 检测框→跟踪/快照：优先用整段实测样本，旧样本缺失时退回分段和
        track_s = self._win_stat("py_track_snap_ms")
        if track_s is None:
            py_track = (t.get("py_prep_ms") or 0.0) + (t.get("py_track_ms") or 0.0) \
                + (t.get("py_snap_ms") or 0.0)
            track_stage = {"from": "检测框", "to": "跟踪/快照",
                           "note": "结果整理+跟踪+快照",
                           **self._stat_or_fallback("py_track_snap_ms", py_track)}
        else:
            track_stage = {"from": "检测框", "to": "跟踪/快照",
                           "note": "结果整理+跟踪+快照",
                           **self._stat_fields(track_s)}
        stages.append(track_stage)
        stages.append({"from": "跟踪快照", "to": "坐标推送",
                       **self._stat_or_fallback("py_push_ms")})
        total_s = self._stat_or_fallback("lag_ms")
        total = total_s["ms"]
        stream_lag = None
        if self._stream_ts > 0 and self._last_detect_ts > 0:
            stream_lag = round(max(0.0, self._stream_ts - self._last_detect_ts) * 1000.0, 1)
        def _item(label, key, note="", fallback=None):
            d = self._stat_or_fallback(key, fallback)
            if d["ms"] is None:
                return None
            return {"name": label, "note": note, **d}

        # 主链路两段的子项（总—分关系，子项之和 ≈ 父卡片）
        if fast.get("inferred"):
            infer_subs = []
            for label, key, note, fb in (
                ("推理绑定输入", "setio_ms", "rknn_set_io_mem / 输入就绪",
                 float(fast.get("setio_ms") or 0.0)),
                ("推理执行", "run_ms", "RKNN 双核 NPU", float(fast.get("run_ms") or 0.0)),
                ("推理取输出", "get_ms", "等待推理输出", float(fast.get("get_ms") or 0.0)),
            ):
                it = _item(label, key, note, fb)
                if it:
                    infer_subs.append(it)
            if infer_subs:
                infer_stage["subs"] = infer_subs
                infer_stage["sub_note"] = "子项之和 ≈ 本段"
        track_subs = []
        for label, key, note in (
            ("检测结果整理", "py_prep_ms", "格式化/坐标换算"),
            ("跟踪更新", "trk_upd_ms", "ByteTrack 关联+卡尔曼"),
            ("雷达匹配", "radar_ms", "雷达目标挂到轨迹"),
            ("快照生成", "py_snap_ms", "生成推送目标列表"),
            ("OCR 排队", "ocrq_ms", "准备快照并投递后台 OCR"),
        ):
            it = _item(label, key, note)
            if it:
                track_subs.append(it)
        if track_subs:
            track_stage["subs"] = track_subs
            track_stage["sub_note"] = "子项之和 ≈ 本段（无 OCR 排队的帧少一项）"

        # 诊断计时器（5s 秒表趋势均值）
        diag = {}
        for timer in (_timer_detect, _timer_decode, _timer_ocr):
            try:
                snap = timer.snapshot()
            except Exception:
                snap = {}
            for name, ms in snap.items():
                diag[(timer.tag, name)] = ms

        detail_groups = []
        # 1) 后台/异步：与主链路并行，不参与累加
        bg_items = []
        it = _item("OCR 取帧时间差", "ocr_dt_ms",
                   "后台 OCR 取到帧与检测帧的时间差（含排队），越大越易裁偏")
        if it:
            bg_items.append(it)
        for (tag, name), ms in diag.items():
            if tag == _timer_ocr.tag:
                bg_items.append({"name": f"车牌取图·{name}", "ms": ms,
                                 "p95": None, "jitter": None,
                                 "note": "后台 OCR 线程均值，不占主链路"})
        if bg_items:
            detail_groups.append({"title": "独立·后台异步（不累加）", "items": bg_items})

        # 2) 主链路间隙/偶发：不属于上面任何分段，不单独累加进分段和
        gap_items = []
        if fast.get("inferred"):
            it = _item("等空闲缓冲", "wait_free_ms", "解码出帧后等空闲推理 bank 的间隙",
                       float(fast.get("wait_free_ms") or 0.0))
            if it:
                gap_items.append(it)
        far_ms = diag.get((_timer_detect.tag, "远景检测"))
        if far_ms is not None:
            gap_items.append({"name": "检测·远景检测", "ms": far_ms, "p95": None,
                              "jitter": None,
                              "note": "偶发远景补检，触发时已计入「检测结果整理」"})
        for (tag, name), ms in diag.items():
            if tag == _timer_decode.tag:
                gap_items.append({"name": f"解码·{name}", "ms": ms, "p95": None,
                                  "jitter": None, "note": "仅 Python 回退解码路径"})
        if gap_items:
            detail_groups.append({"title": "独立·主链路间隙/偶发", "items": gap_items})

        # 3) 循环空闲与状态指标：不是单帧处理耗时
        state_items = []
        wait_ms = diag.get((_timer_detect.tag, "等帧"))
        if wait_ms is not None:
            state_items.append({"name": "检测·等帧", "ms": wait_ms, "p95": None,
                                "jitter": None,
                                "note": "检测线程等下一帧结果的空闲时间，不计入单帧耗时"})
        if stream_lag is not None:
            state_items.append({"name": "码流滞后", "ms": stream_lag, "p95": None,
                                "jitter": None,
                                "note": "已发出码流领先最后一次检测的时长（框外推依据）"})
        if state_items:
            detail_groups.append({"title": "独立·循环空闲/状态（不计入单帧）",
                                  "items": state_items})
        return {
            "available": bool(total is not None or fast.get("inferred")),
            "mode": "native" if fast.get("inferred") else "py",
            "stages": stages,
            "detail_groups": detail_groups,
            "total_ms": total,
            "total_p95": total_s["p95"],
            "total_jitter": total_s["jitter"],
            "engine_ms": (eng_s or {}).get("ms"),
            "engine_p95": (eng_s or {}).get("p95"),
            "infer_ms": (infer_s or {}).get("ms"),
            "stream_lag_ms": stream_lag,
        }

    def _fast_snapshot(self, wait_ms: int = 40, min_ts: float = 0.0):
        """从原生引擎同步抓一帧原始解码图及其码流时间戳（秒）。

        min_ts > 0 时丢弃早于该时刻 0.15s 以上的旧快照（并发抓图残留），
        重新请求一帧，避免用旧画面配当前车辆框裁偏。
        """
        eng = self._fast
        if eng is None or av is None:
            return None, None
        try:
            # 优先从原生引擎的解码帧内存环形缓存取最接近目标时刻的帧：不用等下一帧
            # RGA 快照，OCR 也能拿到与检测同一时刻的画面（车辆框不外推，车牌更贴）
            near = getattr(eng, "get_snapshot_near", None)
            if near is not None:
                want_ms = int(round(float(min_ts) * 1000.0)) if min_ts > 0 else -1
                # OCR 任务在队列里可能晚几百毫秒才裁图，容差放宽到缓存窗口量级，
                # 尽量取回检测同一时刻的画面，而不是被迫用未来帧
                snap = near(want_ms, 1000 if min_ts > 0 else 0)
                if snap is not None:
                    data, pts = snap
                    snap_ts = float(pts) / 1000.0
                    if min_ts <= 0 or snap_ts >= min_ts - 0.15:
                        w, h = self._fast_w, self._fast_h
                        nv12 = np.frombuffer(data, dtype=np.uint8).reshape(h * 3 // 2, w)
                        return av.VideoFrame.from_ndarray(nv12, format="nv12"), snap_ts
        except Exception:
            pass
        try:
            deadline = time.time() + max(0, int(wait_ms)) / 1000.0
            with self._snap_lock:
                while not self.stop_event.is_set():
                    snap = eng.get_snapshot()
                    if snap is not None:
                        data, pts = snap
                        snap_ts = float(pts) / 1000.0
                        if min_ts <= 0 or snap_ts >= min_ts - 0.15:
                            w, h = self._fast_w, self._fast_h
                            nv12 = np.frombuffer(data, dtype=np.uint8).reshape(h * 3 // 2, w)
                            return av.VideoFrame.from_ndarray(nv12, format="nv12"), snap_ts
                    if time.time() >= deadline:
                        return None, None
                    eng.request_snapshot()
                    time.sleep(0.002)
            return None, None
        except Exception as exc:
            log.debug("原生帧快照失败: %s", exc)
            return None, None

    def _grab_fast_fd(self, min_ts: float = 0.0):
        """零拷贝抓取原生引擎环形缓存里最接近 min_ts 的一帧（NV12 dma-buf fd）。

        返回 {"eng", "slot", "fd", "w", "h", "snap_ts"} 或 None；调用方必须用
        _release_fast_fd / _retain_fast_fd 管理引用。原生扩展不支持或时间不符返回 None。
        CCTV_OCR_FD=0/off 可关闭走旧 PyAV 快照路（A/B 对照用）。
        """
        if str(os.environ.get("CCTV_OCR_FD", "1")).strip().lower() in ("0", "off", "false", "no"):
            return None
        eng = self._fast
        grab = getattr(eng, "grab_snapshot_fd", None) if eng is not None else None
        if grab is None:
            return None
        try:
            want_ms = int(round(float(min_ts) * 1000.0)) if min_ts > 0 else -1
            snap = grab(want_ms, 1000 if min_ts > 0 else 0)
            if snap is None:
                return None
            slot, fd, w, h, pts = snap
            snap_ts = float(pts) / 1000.0
            if min_ts > 0 and snap_ts < min_ts - 0.15:
                try:
                    eng.release_snapshot_fd(int(slot))
                except Exception:
                    pass
                return None
            return {"eng": eng, "slot": int(slot), "fd": int(fd),
                    "w": int(w), "h": int(h), "snap_ts": snap_ts}
        except Exception as exc:
            log.debug("零拷贝抓帧失败: %s", exc)
            return None

    def _retain_fast_fd(self, info):
        """为同批多个 OCR 任务共用同一帧追加一次槽位引用；失败返回 None。"""
        try:
            eng = info.get("eng")
            if eng is not None and eng.retain_snapshot_fd(int(info["slot"])):
                return info
        except Exception:
            pass
        return None

    def _release_fast_fd(self, info) -> None:
        if not info:
            return
        try:
            eng = info.get("eng")
            if eng is not None:
                eng.release_snapshot_fd(int(info["slot"]))
        except Exception:
            pass

    def _fast_frame(self, wait_ms: int = 40):
        """从原生引擎同步抓一帧原始解码图（NV12→AV 帧），供 OCR / 远景 ROI 使用。

        只在需要原图时调用（OCR 约每 2 秒、远景补检按 interval），不在每帧热路径上；
        原生引擎解码的是唯一一路低清流，Python 侧不再另开硬解（避免 MPP 会话争用）。
        """
        frame, _ts = self._fast_snapshot(wait_ms)
        return frame

    def _motion_gray(self):
        """抓一帧降采样灰度图（MOTION_W x MOTION_H）及码流时间戳，供运动估计使用。"""
        eng = self._fast
        if eng is not None:
            w, h = int(self._fast_w or 0), int(self._fast_h or 0)
            if w <= 0 or h <= 0:
                return None, 0.0
            # 优先从解码帧环形缓存直接取最新帧，立即返回，不和 OCR 抢按需快照
            try:
                near = getattr(eng, "get_snapshot_near", None)
                snap = near(-1, 0) if near is not None else None
                if snap is not None:
                    data, pts = snap
                    if len(data) >= w * h:
                        # NV12 的 Y 平面就是完整灰度图，直接切片缩放，省去色彩转换
                        y = np.frombuffer(data, dtype=np.uint8, count=w * h).reshape(h, w)
                        small = cv2.resize(y, (MOTION_W, MOTION_H),
                                           interpolation=cv2.INTER_AREA)
                        return small, float(pts) / 1000.0
            except Exception:
                pass
            deadline = time.time() + 0.04
            try:
                with self._snap_lock:
                    while not self.stop_event.is_set() and time.time() < deadline:
                        snap = eng.get_snapshot()
                        if snap is None:
                            eng.request_snapshot()
                            time.sleep(0.002)
                            continue
                        data, pts = snap
                        if len(data) < w * h:
                            break
                        # NV12 的 Y 平面就是完整灰度图，直接切片缩放，省去色彩转换
                        y = np.frombuffer(data, dtype=np.uint8, count=w * h).reshape(h, w)
                        small = cv2.resize(y, (MOTION_W, MOTION_H),
                                           interpolation=cv2.INTER_AREA)
                        return small, float(pts) / 1000.0
            except Exception as exc:
                log.debug("运动估计抓帧失败: %s", exc)
            return None, 0.0
        with self._frame_lock:
            vf = self._last_frame
        if vf is None:
            return None, 0.0
        try:
            arr = vf.to_ndarray(format="gray")
            small = cv2.resize(arr, (MOTION_W, MOTION_H), interpolation=cv2.INTER_AREA)
            ts = self._stream_ts if self._stream_ts > 0 else time.time()
            return small, ts
        except Exception:
            return None, 0.0

    def _motion_loop(self, motion):
        """低频采样灰度帧喂给运动估计器（约 15Hz），并在这里消费异步光流任务。

        检测线程只登记目标（queue_prefetch），cv2 LK（每次 1~2ms）在本线程执行，
        不再卡检测线程的「跟踪更新 / 坐标推送」。
        """
        next_at = time.time()
        wake = getattr(motion, "_flow_wake", None)
        while not self.stop_event.is_set():
            gray, ts = self._motion_gray()
            if gray is not None:
                try:
                    motion.push_frame(ts, gray)
                except Exception:
                    log.debug("运动估计更新失败", exc_info=True)
            try:
                motion.service_pending()
            except Exception:
                log.debug("异步光流任务失败", exc_info=True)
            next_at += MOTION_SAMPLE_INTERVAL
            while not self.stop_event.is_set():
                wait = next_at - time.time()
                if wait <= 0:
                    break
                if wake is not None:
                    if wake.wait(timeout=wait):
                        wake.clear()
                        try:
                            motion.service_pending()
                        except Exception:
                            log.debug("异步光流任务失败", exc_info=True)
                        continue
                    break
                time.sleep(wait)
                break
            if next_at - time.time() < -MOTION_SAMPLE_INTERVAL:
                next_at = time.time()

    def _report_frame_bgr(self, ts: float):
        """取一帧原分辨率 BGR 图用于难例样本上传（避免把模型输入小图当标注样本）。

        原生管线从引擎快照取 1080p NV12 转 BGR；非原生管线取原始解码帧
        （_detect_av / _last_frame）。由 report_detections 在通过节流/去重后才调用，
        不在每帧热路径上。
        """
        if self._fast is not None:
            # 必须取「检测框对应的那一帧」：以前直接拿引擎最新快照，比检测帧晚 1~3 帧，
            # 运动车辆的上传样本框会整体落在车后面（标注图上就是偏移）。
            # 优先从解码帧环形缓存取最接近检测时刻 ts 的帧，取不到才退回最新帧。
            vf = None
            try:
                vf, _snap_ts = self._fast_snapshot(60, min_ts=float(ts or 0.0))
            except Exception:
                vf = None
            if vf is None:
                vf = self._fast_frame(40)
            if vf is None:
                return None
            try:
                return _frame_to_bgr(vf, int(self._fast_w), int(self._fast_h))
            except Exception as exc:
                log.debug("检测样本原图转换失败: %s", exc)
                return None
        with self._frame_lock:
            avf = None
            if self._detect_av is not None and abs(self._detect_av[0] - ts) < 1e-3:
                avf = self._detect_av[1]
            if avf is None:
                avf = self._last_frame
        if avf is None:
            return None
        try:
            return _frame_to_bgr(avf, int(avf.width), int(avf.height))
        except Exception as exc:
            log.debug("检测样本原图转换失败: %s", exc)
            return None

    def _request_hi_capture(self, timeout: float = 12.0):
        """等下一个主码流关键帧并硬解一帧原分辨率 BGR（4K 抓图）。

        返回 (img, frame_ts)：img 为原分辨率 BGR 图，frame_ts 为该帧按主码流
        PTS 映射到显示时间轴的时刻（用于按轨迹外推车辆位置）；失败返回 None。
        timeout 需大于主码流关键帧间隔（实测 4K AV1 约 5~6s，留余量防偶发超时）。
        """
        if not self._hi_enabled:
            return None
        with self._hi_capture_lock:
            return self._request_hi_capture_locked(timeout)

    def _request_hi_capture_locked(self, timeout: float = 12.0):
        if not self._hi_enabled:
            return None
        with self._hi_lock:
            self._hi_batch = []
            self._hi_collecting = False
            self._hi_evt_batch.clear()
            self._hi_evt_req.set()
        t0 = time.time()
        if not self._hi_evt_batch.wait(timeout):
            with self._hi_lock:
                self._hi_evt_req.clear()
                self._hi_collecting = False
            log.debug("高清关键帧抓取超时（%.1fs）", timeout)
            return None
        with self._hi_lock:
            batch = self._hi_batch
            self._hi_batch = []
        if not batch:
            return None
        dec_name = {"av1": "av1_rkmpp", "h264": "h264_rkmpp",
                    "hevc": "hevc_rkmpp", "vp9": "vp9_rkmpp"}.get(self._hi_codec, "")
        if not dec_name:
            return None
        try:
            from av.codec.hwaccel import HWAccel
            hw = HWAccel("rkmpp", allow_software_fallback=False, is_hw_owned=True)
            ctx = av.CodecContext.create(dec_name, "r", hwaccel=hw)
            if self._hi_codec in ("av1", "vp9") and self._hi_extradata:
                try:
                    ctx.extradata = self._hi_extradata
                except Exception:
                    pass
            frame = None
            frame_pts = None
            frame_tb = None
            for payload, pts_sec, _ts in batch:
                pkt = av.Packet(payload)
                if pts_sec is not None:
                    try:
                        pkt.pts = int(round(pts_sec * 1_000_000))
                        pkt.time_base = Fraction(1, 1_000_000)
                    except Exception:
                        pass
                fr = ctx.decode(pkt)
                if fr:
                    # 取批次里最后解出的帧：它最接近当前检测/OCR 时刻，按轨迹外推
                    # 车辆位置时偏差最小（只解关键帧本身会落后半个批次时长）
                    frame = fr[-1]
                    frame_pts = frame.pts
                    frame_tb = frame.time_base
            try:
                # 冲掉解码器重排缓冲里最后几帧：硬件解码器会滞后约 3~4 帧才吐帧，
                # flush 后能拿到批次最后一包对应的最新画面
                tail = ctx.decode(None)
                if tail:
                    f = tail[-1]
                    frame = f
                    frame_pts = f.pts
                    frame_tb = f.time_base
            except Exception:
                pass
            try:
                ctx.close()
            except Exception:
                pass
            if frame is None:
                log.debug("高清关键帧解码未出帧（%s，包数=%d）", self._hi_codec, len(batch))
                return None
            arr = frame.to_ndarray(format="bgr24")
            frame_ts = None
            try:
                origin = self._pts_origin
                if frame_pts is not None and origin is not None:
                    fb = float(frame_pts * (frame_tb or Fraction(1, 1_000_000)))
                    frame_ts = float(origin[1]) + (fb - float(origin[0]))
            except Exception:
                frame_ts = None
            if frame_ts is None:
                frame_ts = float(batch[-1][2] or time.time())
            log.info("高清样本抓图成功: %dx%d %s（等待 %.0fms）",
                     arr.shape[1], arr.shape[0], self._hi_codec, (time.time() - t0) * 1000)
            return np.ascontiguousarray(arr), frame_ts
        except Exception as exc:
            log.debug("高清关键帧解码失败: %s", exc)
            return None

    def _capture_det_hi_sample(self):
        """为标注样本抓一张高清原图，并在该图上重跑检测让框与图对齐。"""
        if not self._hi_enabled or self._detector is None:
            return None
        cap = self._request_hi_capture()
        if not cap:
            return None
        img, _frame_ts = cap
        if img is None:
            return None
        h, w = img.shape[:2]
        boxes: list[dict] = []
        weak: list[dict] = []
        try:
            # weak_out：不覆盖主检测线程共用的 detector.last_weak
            dets = self._detector.detect(img, conf=float(self.conf or 0.42), weak_out=weak)
        except Exception as exc:
            log.debug("高清样本重检失败: %s", exc)
            dets, weak = [], []
        for d in dets:
            bbox = d.get("bbox") or []
            if len(bbox) != 4:
                continue
            x, y, bw, bh = (float(v) for v in bbox)
            boxes.append({
                "cls": d.get("cls") or "",
                "bbox": [round(max(0.0, min(x / w, 1.0)), 5),
                         round(max(0.0, min(y / h, 1.0)), 5),
                         round(max(0.0, min(bw / w, 1.0)), 5),
                         round(max(0.0, min(bh / h, 1.0)), 5)],
                "conf": round(float(d.get("conf") or 0.0), 4),
            })
        for b in weak:
            nb = b.get("bbox") or []
            if len(nb) != 4:
                continue
            try:
                boxes.append({"cls": b.get("cls") or "",
                              "bbox": [round(float(v), 5) for v in nb],
                              "conf": round(float(b.get("conf") or 0.0), 4)})
            except (TypeError, ValueError):
                continue
        return img, boxes

    def _queue_det_report(self, detections, weak, det_w: int, det_h: int, ts: float):
        with self._det_req_lock:
            self._det_req = (list(detections or []), list(weak or []),
                             int(det_w), int(det_h), float(ts))
        self._det_evt.set()

    def _det_reporter_loop(self):
        """后台线程：决定是否上报检测样本，必要时抓 4K 关键帧/重检/编码上传。"""
        from . import cloud_sync
        while not self.stop_event.is_set():
            if not self._det_evt.wait(0.5):
                continue
            self._det_evt.clear()
            with self._det_req_lock:
                req = self._det_req
                self._det_req = None
            if not req:
                continue
            dets, weak, dw, dh, ts = req
            try:
                if self._hi_enabled:
                    # 有高清抓图能力：只用 4K 关键帧重检后的画面；抓不到就跳过，
                    # 不回退低清检测流，保证上传的一定是源最高画质
                    cloud_sync.report_detections(
                        None, dets, weak, frame_fn=None, det_size=(dw, dh),
                        hi_capture_fn=self._capture_det_hi_sample,
                    )
                elif self._dual_active:
                    # 主码流比检测流清晰但高清抓图不可用：不上传低清样本
                    continue
                else:
                    cloud_sync.report_detections(
                        None, dets, weak,
                        frame_fn=lambda: self._report_frame_bgr(ts),
                        det_size=(dw, dh),
                    )
            except Exception as exc:
                log.debug("检测样本上报异常: %s", exc)

    # ---------- 车牌（rec / pdet）高画质样本后台上报 ----------
    def _queue_plate_sample(self, job: dict) -> None:
        """PlateWorker 回调：车牌样本交给后台线程做高清抓图与上报，避免阻塞 OCR。"""
        try:
            self._plate_sample_q.put_nowait(job)
        except queue.Full:
            log.debug("车牌样本队列已满，跳过本次样本上报")

    def _plate_reporter_loop(self):
        while not self.stop_event.is_set():
            try:
                job = self._plate_sample_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._report_plate_sample(job)
            except Exception as exc:
                log.debug("车牌样本上报异常: %s", exc)

    def _capture_plate_hi_sample(self, track):
        """在主码流高清（如 4K）帧上裁出目标车辆原分辨率区域并重跑车牌定位/识别。

        高清帧是等来的下一个关键帧，比 OCR 取图时刻晚：按轨迹外推目标在该帧时刻
        的位置再裁（并留边距兜住外推误差与两路流的时间差），在裁图上重跑车牌检测/
        识别，让上传的样本图与坐标都来自高清画面本身。失败返回 None。
        """
        if not self._hi_enabled:
            return None
        cap = self._request_hi_capture()
        if not cap:
            return None
        img, frame_ts = cap
        if img is None:
            return None
        fh, fw = img.shape[:2]
        bbox = None
        tracker = self._tracker
        tid = getattr(track, "id", None)
        tr = None
        if tracker is not None and tid is not None:
            try:
                tr = tracker.tracks.get(tid)
            except Exception:
                tr = None
        if tr is not None:
            try:
                bbox = tr.at(frame_ts, max_extrap=2.0)[0]
                # 高清帧时刻可能略早于最近一次检测（等关键帧批次 + 解码耗时）：
                # Track.at 只按速度向前外推，这里往回修正到帧时刻
                dt = float(frame_ts) - float(getattr(tr, "detect_ts", frame_ts) or frame_ts)
                if dt < -0.02:
                    dt = max(dt, -1.0)
                    vel = getattr(tr, "vel", None) or (0.0, 0.0)
                    bbox = [bbox[0] + float(vel[0]) * dt, bbox[1] + float(vel[1]) * dt,
                            bbox[2], bbox[3]]
            except Exception:
                bbox = None
        if not bbox:
            try:
                bbox = list(track.bbox)
            except Exception:
                return None
        try:
            x, y, w, h = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return None
        if w <= 0 or h <= 0:
            return None
        # 边距比 1080p 裁图略大：关键帧比检测帧晚，外推/时间对齐误差靠边距兜住
        pad_x, pad_y = w * 0.14, h * 0.16
        x0 = max(0, int(x - pad_x))
        y0 = max(0, int(y - pad_y))
        x1 = min(fw, int(x + w + pad_x))
        y1 = min(fh, int(y + h + pad_y))
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        try:
            from .ocr import read_plate_crop
            from . import plate as plate_mod
            result = read_plate_crop(crop, (0, 0))
            weak = plate_mod.get_last_weak()
            located, decoded = plate_mod.get_last_status()
        except Exception as exc:
            log.debug("高清车牌样本识别失败: %s", exc)
            return None
        conf = 0.0
        if result:
            conf = max(float(result.get("conf") or 0.0),
                       float(result.get("det_conf") or 0.0))
        return {"crop": crop, "result": result, "weak": weak,
                "located": located, "decoded": decoded, "conf": conf}

    def _report_plate_sample(self, job: dict) -> None:
        """后台上报车牌样本：4K 源先在主码流高清帧上重裁车辆并重跑车牌识别。"""
        track = job.get("track")
        result = job.get("result")
        prev_plate = job.get("prev_plate")
        crop = job.get("crop")
        weak = job.get("weak") or []
        located = bool(job.get("located"))
        decoded = bool(job.get("decoded"))
        conf = float(job.get("conf") or 0.0)
        if not cloud_sync.plate_sample_due(
                track, result, prev_plate=prev_plate, good_conf=PLATE_UPLOAD_CONF,
                weak=weak, located=located, conf=conf):
            return
        hi_used = False
        if self._hi_enabled:
            now_t = time.time()
            if now_t - self._plate_capture_at < PLATE_SAMPLE_HI_SEC:
                return
            self._plate_capture_at = now_t
            hi = self._capture_plate_hi_sample(track)
            if hi is None:
                log.debug("高清车牌样本抓取失败，跳过本次上报（不上传低清样本）")
                return
            crop = hi["crop"]
            result = hi["result"]
            weak = hi["weak"]
            located = hi["located"]
            decoded = hi["decoded"]
            conf = hi["conf"]
            hi_used = True
            log.info("高清车牌样本抓图成功: 车辆区域 %dx%d（重识别置信度 %.2f）",
                     crop.shape[1], crop.shape[0], conf)
        elif self._dual_active:
            # 主码流比检测流清晰但当前无法抓高清帧：不上传低清样本
            return
        extra = {"hi": True} if hi_used else None
        try:
            cloud_sync.report_result(track, result, prev_plate=prev_plate,
                                     good_conf=PLATE_UPLOAD_CONF, extra=extra)
        except Exception:
            log.debug("车牌识别样本上报失败", exc_info=True)
        try:
            cloud_sync.report_plate_detections(
                crop, weak, extra=extra, located=located, decoded=decoded,
                conf=conf, result=result)
        except Exception:
            log.debug("车牌检测样本上报失败", exc_info=True)

    def _far_crop(self, cfg: dict, ts: float):
        """从被检测帧的 YUV 平面裁出远景 ROI（或整帧）并转 BGR，返回 (bgr, (x0, y0))。"""
        if self._fast is not None:
            vf = self._fast_frame(40)
        else:
            with self._frame_lock:
                vf = None
                if self._detect_av is not None and self._detect_av[0] == ts:
                    vf = self._detect_av[1]
                if vf is None:
                    vf = self._last_frame
        if vf is None:
            return None
        try:
            if getattr(getattr(vf, "format", None), "name", "") != "yuv420p":
                vf = vf.reformat(format="yuv420p")
        except Exception as exc:
            self._stat_far_err += 1
            self._stat_far_err_msg = f"转 yuv420p 失败: {exc}"[:200]
            return None
        fw, fh = int(vf.width) & ~1, int(vf.height) & ~1
        if cfg.get("mode") == "roi":
            cx, cy, rw, rh = (float(v) for v in (cfg.get("roi") or [0.5, 0.55, 0.5, 0.5]))
            w = max(16, int(round(rw * fw)) // 2 * 2)
            h = max(16, int(round(rh * fh)) // 2 * 2)
            w = min(w, fw)
            h = min(h, fh)
            x0 = int(round(cx * fw - w / 2.0)) & ~1
            y0 = int(round(cy * fh - h / 2.0)) & ~1
            x0 = max(0, min(fw - w, x0))
            y0 = max(0, min(fh - h, y0))
        else:
            x0, y0, w, h = 0, 0, fw, fh
        if w < 16 or h < 16:
            return None
        try:
            planes = vf.planes
            yp = planes[0]
            Y = np.frombuffer(yp, dtype=np.uint8).reshape(yp.height, yp.line_size)[:, :fw]
            cw, ch = w // 2, h // 2
            cx0, cy0 = x0 // 2, y0 // 2
            yuv = np.empty((h * 3 // 2, w), dtype=np.uint8)
            yuv[:h] = Y[y0:y0 + h, x0:x0 + w]
            flat = yuv.reshape(-1)
            for idx, base in ((1, h * w), (2, h * w + ch * cw)):
                p = planes[idx]
                uv = np.frombuffer(p, dtype=np.uint8).reshape(p.height, p.line_size)[:, :fw // 2]
                flat[base:base + ch * cw].reshape(ch, cw)[:] = uv[cy0:cy0 + ch, cx0:cx0 + cw]
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        except Exception as exc:
            self._stat_far_err += 1
            self._stat_far_err_msg = f"远景裁图失败: {type(exc).__name__}: {exc}"[:200]
            return None
        return np.ascontiguousarray(bgr), (x0, y0)

    @staticmethod
    def _far_overlap(a: list, b: list) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def _far_detect_once(self, detector, base: list[dict], ts: float) -> list[dict]:
        """到点就跑一次远景模型；返回去重后并入本帧检测结果的远景框（源帧坐标）。"""
        cfg = self._far_cfg
        if cfg is None:
            return []
        now = time.time()
        self._far_next = now + float(cfg.get("interval") or 1.0)
        res = self._far_crop(cfg, ts)
        if res is None:
            return []
        crop, offset = res
        try:
            dets = detector.detect_far(
                crop, offset, self.conf, edge_guard=(cfg.get("mode") == "roi"))
        except Exception as exc:
            self._stat_far_err += 1
            self._stat_far_err_msg = f"{type(exc).__name__}: {exc}"[:200]
            if self._stat_far_err <= 3:
                log.warning("远景检测失败: %s", exc)
            return []
        self._stat_far_pass += 1
        if dets and base:
            kept = []
            for d in dets:
                dup = False
                for b in base:
                    if b.get("cls") != d.get("cls") and not (
                            b.get("cls") in _VEHICLE_LIKE and d.get("cls") in _VEHICLE_LIKE):
                        continue
                    if self._far_overlap(b["bbox"], d["bbox"]) >= 0.35:
                        dup = True
                        break
                if not dup:
                    kept.append(d)
            dets = kept
        self._stat_far_det += len(dets)
        return dets

    def _adapt_ocr_gap(self) -> None:
        """按实测负载微调 OCR 间隔：算力吃紧时少让 OCR 抢 NPU，空闲时再放开。

        轻量化档位阈值更宽（允许到 8s）；高档位主要在 OCR 把检测帧率拉低
        （低于源帧率目标）或 NPU 持续高负载时放宽，空闲后回到基础间隔。
        """
        try:
            from . import sysmon
            u = sysmon.snapshot() or {}
        except Exception:
            return
        cpu, npu = u.get("cpu"), u.get("npu")
        cur, base = float(self._ocr_gap), float(self._ocr_gap_base)
        cpu_num = cpu if isinstance(cpu, (int, float)) else None
        npu_num = npu if isinstance(npu, (int, float)) else None
        if self._light_ocr:
            busy = (cpu_num is not None and cpu_num >= 85) or (
                npu_num is not None and npu_num >= 85)
            idle = (cpu_num is None or cpu_num <= 55) and (
                npu_num is None or npu_num <= 55)
            if busy:
                nxt = min(8.0, max(cur * 1.5, cur + 0.5))
            elif idle:
                nxt = max(base, cur * 0.8)
            else:
                return
        else:
            # 高档位：检测帧率要贴近源帧率（60fps 源目标 ≥55fps，留 8% 余量）。
            # OCR 与主检测共用两个 NPU 核，被 OCR 抢占掉到目标以下就拉大 OCR 间隔，
            # 避免持续抢核把检测帧率压在 50 左右。另用推理耗时窗口尾部（p95-mean）判断
            # 抢核抖动：OCR plate_pose 偶发把主检测推理 p95 顶高 5ms+，此时也拉大 OCR 间隔。
            src_fps = float(self._fps or 30.0)
            fps_now = float(self._cur_fps or 0.0)
            target = min(src_fps, 60.0) * 0.92
            fps_low = fps_now > 0 and fps_now < target
            infer_ws = self._win_stat("infer_ms")
            infer_tail = (infer_ws[1] - infer_ws[0]) if infer_ws else None
            contended = infer_tail is not None and infer_tail >= 4.5
            busy = fps_low or (npu_num is not None and npu_num >= 90) or (
                cpu_num is not None and cpu_num >= 90) or contended
            idle = (not fps_low and fps_now > 0 and fps_now >= target + 2.0
                    and (npu_num is None or npu_num <= 80)
                    and (cpu_num is None or cpu_num <= 80)
                    and (infer_tail is None or infer_tail <= 3.5))
            if busy:
                nxt = min(3.0, max(cur * 1.3, cur + 0.25))
            elif idle and cur > base:
                nxt = max(base, cur * 0.85)
            else:
                return
        nxt = round(nxt, 2)
        if abs(nxt - cur) > 0.05:
            self._ocr_gap = nxt
            log.info("自适应 OCR 间隔: %.2fs -> %.2fs（cpu=%s npu=%s fps=%.1f%s）",
                     cur, nxt, cpu, npu, self._cur_fps,
                     f" infer_tail={infer_tail:.1f}ms" if 'infer_tail' in locals() and infer_tail is not None else "")

    def _want_lowres_detect(self) -> bool:
        """是否给检测单独开低分辨率流（由设备档位策略决定）。"""
        try:
            if str(getattr(self._detector, "device", "") or "").lower() != "npu":
                return False
        except Exception:
            return False
        return bool(self._policy.get("dual_stream"))

    def _detect_quality(self) -> str:
        """检测流画质档位（设备档位策略，CCTV_DETECT_QUALITY 可在 policy 里覆盖）。"""
        return str(self._policy.get("detect_quality") or "1080p")

    # ---------- 打开源 ----------
    def _open(self):
        source = self.source
        url = source
        container = None
        vcodec = ""
        det_url = ""
        det_quality = self._detect_quality()
        # 网络视频直链的签名/节点偶尔会被 googlevideo 403 拒绝，重新解析会换到新链接
        attempts = 4 if self.source_type == "web" else 1
        for attempt in range(attempts):
            if self.source_type == "web":
                from .stream import resolve_stream_ex
                state.set_status(message="正在解析视频地址...")
                # 检测走独立低清流时主码流只透传、板端不解码，可优先选浏览器能硬解的
                # AV1 4K（VP9 4K 很多 PC 只能软解，上屏帧率会忽高忽低）
                try:
                    from .stream import quality_height
                    prefer_av1 = (self._want_lowres_detect()
                                  and quality_height(self.quality) > 1080)
                except Exception:
                    prefer_av1 = False
                url, title, vcodec, det_url = resolve_stream_ex(
                    source, self.quality, det_quality, prefer_av1=prefer_av1)
                state.set_status(title=title or "网络视频流", message="正在连接视频流...")

            options: dict = {}
            if self.source_type == "rtsp":
                options.update({"rtsp_transport": "tcp", "stimeout": "5000000"})
            if url.lower().startswith(("https://", "rtsps://", "rtmps://")):
                # 系统 CA 包过旧时用 pip 自带的 certifi 证书包（仍正常校验证书）：
                # SSL_CERT_FILE 给 OpenCV 软解用，ca_file 给 PyAV/FFmpeg 用
                try:
                    import certifi
                    if not os.environ.get("SSL_CERT_FILE"):
                        os.environ["SSL_CERT_FILE"] = certifi.where()
                    options["ca_file"] = certifi.where()
                except Exception:
                    pass
            if self.source_type == "web":
                # 部分 CDN（如 googlevideo）要求带 Range 与浏览器 UA/Referer，否则返回 403
                options["headers"] = (
                    "Range: bytes=0-\r\n"
                    "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36\r\n"
                    "Referer: https://www.youtube.com/\r\n"
                )
            try:
                container = av.open(url, options=options) if options else av.open(url)
                break
            except Exception as exc:
                if attempt >= attempts - 1:
                    raise
                log.warning("打开视频流失败（第 %d/%d 次），重新解析地址后重试：%s",
                            attempt + 1, attempts, exc)
                state.set_status(message="视频流被拒绝，正在重新解析地址...")
                time.sleep(0.5)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        cc = stream.codec_context
        name = (cc.name or "").lower()
        if name not in ("h264", "hevc", "vp9", "av1"):
            raise RuntimeError(f"中继模式暂只支持 H.264/H.265/VP9/AV1，当前是 {name}")
        extra = bytes(cc.extradata or b"")
        if name == "vp9":
            # VP9（webm）：裸帧原样透传，没有 SPS/PPS 描述块；浏览器 WebCodecs 按 codec 串解码
            mode = "raw"
            extra = b""
            codec_str = vcodec if vcodec.startswith("vp09") else ""
            if not codec_str:
                is_2k = (cc.height or 0) >= 1440
                codec_str = "vp09.00.51.08" if is_2k else "vp09.00.41.08"
        elif name == "av1":
            # AV1（mp4 av01）：包是长度前缀 OBU，原样透传；av1C 描述块（extradata）随 cfg
            # 下发，浏览器 WebCodecs 用 description 配硬件解码器，关键帧标记用 raw 帧头
            mode = "raw"
            codec_str = vcodec if vcodec.startswith("av01") else _av1_codec_string(cc.height or 0)
        else:
            mode = "avcc" if extra[:1] == b"\x01" else "annexb"
            if mode == "avcc":
                self._annexb_head = _annexb_from_avcc(extra)
            codec_str = _codec_string(extra) if mode == "avcc" else "avc1.42E01E"

        self._src_w = cc.width
        self._src_h = cc.height
        self._codec_name = name
        if not self._dual_active:
            self._det_has_b = 1 if getattr(cc, "has_b_frames", 0) else 0
            if self._det_has_b:
                log.warning("检测流 %s %dx%d 含 B 帧（重排会多等约 1 帧）；"
                            "RTSP 摄像头请在编码设置里关闭 B 帧（B 帧数=0）",
                            name, self._src_w, self._src_h)
            elif name:
                log.info("检测流 %s %dx%d 无 B 帧", name, self._src_w, self._src_h)
        self._src_vcodec = codec_str
        # 主码流高清抓图能力（4K 源 + RKMPP 硬解可用）：上报标注样本时按需解一帧
        self._hi_codec = name
        self._hi_extradata = extra
        self._hi_mode = mode
        self._hi_head = self._annexb_head if mode == "avcc" else b""
        try:
            from . import hwdecode
            dec = {"av1": "av1_rkmpp", "h264": "h264_rkmpp",
                   "hevc": "hevc_rkmpp", "vp9": "vp9_rkmpp"}.get(name, "")
            self._hi_enabled = bool(
                dec and dec in av.codecs_available and hwdecode.available()
                and max(self._src_w or 0, self._src_h or 0) >= 2560)
        except Exception:
            self._hi_enabled = False
        if self._hi_enabled:
            log.info("样本高清抓图就绪：主码流 %dx%d %s（按需硬解关键帧）",
                     self._src_w, self._src_h, name)
        # 主码流明显高于检测流档位、且设备策略要求双流时，检测改解低分辨率流（显示仍透传主码流）
        try:
            from .stream import quality_height
            det_h = quality_height(det_quality)
        except Exception:
            det_h = 1080
        if det_url and self._want_lowres_detect() and self._src_h > det_h * 1.2:
            self._det_url = det_url
            self._dual_active = True
            log.info("检测使用独立低分辨率流（%s），显示仍为 %dx%d 原始码流",
                     det_quality, self._src_w, self._src_h)
        else:
            self._det_url = ""
            self._dual_active = False
        # 双流检测时主码流若明显更高清，单独持续硬解主码流给车牌 OCR 裁 ROI（4K 裁剪）
        self._ocr4k_active = False
        self._ocr4k_latest = None
        self._ocr4k_hits = self._ocr4k_misses = 0
        self._ocr4k_decoded = self._ocr4k_dropped = 0
        with self._ocr4k_lock:
            for w in self._ocr4k_waiters:
                w.cancel()
            self._ocr4k_waiters = []
        if self._dual_active and self._src_h > det_h * 1.2:
            try:
                from . import hwdecode as _hwdec
                dec = {"av1": "av1_rkmpp", "vp9": "vp9_rkmpp",
                       "h264": "h264_rkmpp", "hevc": "hevc_rkmpp"}.get(name, "")
                self._ocr4k_active = bool(
                    dec and dec in av.codecs_available and _hwdec.available()
                    and self._src_w and self._src_h)
            except Exception:
                self._ocr4k_active = False
        if self._ocr4k_active:
            log.info("主码流高清裁剪解码已启用：%s %dx%d（OCR 裁 4K ROI）",
                     name, self._src_w, self._src_h)
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        self._fps = fps if 5 <= fps <= 61 else 30.0
        self._cfg = {
            "codec": codec_str,
            "w": self._src_w,
            "h": self._src_h,
            "format": mode,
            # avcc（H.264/HEVC）与 AV1（av1C）都需要描述块；VP9 裸帧没有
            "description": (base64.b64encode(extra).decode()
                            if (mode == "avcc" or name == "av1") else ""),
        }
        log.info("中继就绪: %s %dx%d @%.1ffps %s codec=%s",
                 name, self._src_w, self._src_h, self._fps, mode, codec_str)
        state.set_status(message="正在分析", width=self._src_w, height=self._src_h)
        return container, stream, mode

    # ---------- 解复用转发 ----------
    def _relay_loop(self, container, stream, mode):
        budget = 1.0 / self._fps
        next_at = time.time()
        last_key = True
        # 时间戳按 PTS（显示时刻）映射到挂钟时间轴，而不是包序号。带 B 帧的流
        # 包是按解码顺序到达的（I P B B），序号记账会把显示顺序相邻的帧打出
        # 「一进一退」的时间戳（+50ms/-17ms）；浏览器按帧时间戳播放/合成时就会
        # 反复跳回上一帧再前进，肉眼就是「画面突然卡一下」。PTS 在显示顺序上
        # 严格递增，映射后前端拿到的帧时间戳才是单调的。拿不到 PTS 的裸流退回
        # 序号记账（原来 ts = 首包时刻 + 包序号 / 帧率）。
        t_base = 0.0
        pts_base: float | None = None
        seq = 0
        # 显示流同步缓冲队列：(到期挂钟时刻, ts, data, key)
        pending_display: deque = deque()

        def flush_display(force: bool = False):
            now = time.time()
            while pending_display and (force or pending_display[0][0] <= now):
                _, pts, buf, kf = pending_display.popleft()
                if pts > self._stream_ts:
                    self._stream_ts = pts
                state.push_h264(pts, buf, kf, self._cfg)

        try:
            for packet in container.demux(stream):
                if self.stop_event.is_set():
                    break
                data = bytes(packet) if packet.size else b""
                if not data:
                    continue
                flush_display()
                now_wall = time.time()
                pts_sec = None
                try:
                    tb = packet.time_base or stream.time_base
                    if packet.pts is not None and tb:
                        pts_sec = float(packet.pts * tb)
                except Exception:
                    pts_sec = None
                if pts_sec is not None:
                    if pts_base is None:
                        pts_base = pts_sec
                        t_base = now_wall
                        self._pts_origin = (pts_base, t_base)
                    ts = t_base + (pts_sec - pts_base)
                else:
                    if t_base <= 0:
                        t_base = now_wall
                    ts = t_base + seq * budget
                seq += 1
                # 与墙钟偏差过大时用墙钟重锚（向后落后 / 向前领先太多都锚），
                # 否则偏差会一直累积。阈值 0.5s：网络抖动/GIL 抢占时时间戳被整体
                # 平移 100ms 会带偏检测线程 KF 的速度估计。
                if abs(ts - now_wall) > 0.5:
                    if pts_sec is not None:
                        t_base = now_wall - (pts_sec - pts_base)
                        self._pts_origin = (pts_base, t_base)
                        ts = t_base + (pts_sec - pts_base)
                    else:
                        t_base = now_wall - seq * budget
                        ts = t_base + seq * budget
                key = bool(packet.is_keyframe)
                last_key = key
                # 4K 高清抓图：有请求时，从下一个主码流关键帧起收集一小段包（AV1 首帧
                # 通常要几包才出图），交给后台请求线程硬解一帧原分辨率画面
                if self._hi_enabled and (self._hi_collecting
                                         or (key and self._hi_evt_req.is_set())):
                    try:
                        hi_payload = data
                        if self._hi_mode == "avcc":
                            hi_payload = self._avcc_to_annexb(data)
                            if key and self._hi_head:
                                hi_payload = self._hi_head + hi_payload
                        with self._hi_lock:
                            if self._hi_collecting:
                                self._hi_batch.append((hi_payload, pts_sec, ts))
                                if len(self._hi_batch) >= self._hi_batch_pkts:
                                    self._hi_collecting = False
                                    self._hi_evt_batch.set()
                            elif key and self._hi_evt_req.is_set():
                                self._hi_evt_req.clear()
                                self._hi_batch = [(hi_payload, pts_sec, ts)]
                                self._hi_collecting = True
                    except Exception as exc:
                        log.debug("高清抓图收集异常: %s", exc)
                if SYNC_BUFFER_SEC > 0:
                    # 主码流延后 D 秒再转发浏览器：上屏画面时刻落在已有真实检测的区间，
                    # 前端直接用真实检测快照插值；检测/OCR 仍然即时喂入，不受影响
                    pending_display.append((ts + SYNC_BUFFER_SEC, ts, data, key))
                else:
                    # 记下码流已经发到哪一帧：检测结果要外推到这里（见 predict_and_push）。
                    # 取最大值：B 帧的 PTS 在解码顺序上会前后跳，显示时钟只往前走。
                    if ts > self._stream_ts:
                        self._stream_ts = ts
                    state.push_h264(ts, data, key, self._cfg)
                if not self._dual_active:
                    self._feed_decoder(key, data, ts, mode, pts_sec)
                elif self._ocr4k_active:
                    self._feed_ocr4k(key, data, ts, mode, pts_sec)
                self._stat_demux += 1
                # 外推推送不需要每包都算（60 次/秒的 Python 快照在板端白占 CPU），
                # 约 12 次/秒；检测完成时还会再推一次
                if self._stat_demux % 5 == 0 and time.time() - self._last_push_at > 0.06:
                    self.predict_and_push()

                next_at += budget
                wait = next_at - time.time()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_at = time.time()
            # 流结束（本地文件播完/断开）：把同步缓冲里剩余显示包按到期顺序发完
            if pending_display and not self.stop_event.is_set():
                deadline = time.time() + min(0.35, SYNC_BUFFER_SEC + 0.05)
                while pending_display and not self.stop_event.is_set() and time.time() < deadline:
                    flush_display()
                    if pending_display:
                        time.sleep(0.005)
                flush_display(force=True)
        except Exception as exc:
            if not self.stop_event.is_set():
                log.warning("解复用结束: %s", exc)
                if self.source_type in ("rtsp", "web"):
                    raise RuntimeError("视频流中断")
        finally:
            if not last_key:
                pass
            container.close()

    def _feed_decoder(self, key: bool, data: bytes, ts: float, mode: str,
                      pts_sec: float | None = None):
        """解码跟不上时丢到下一个关键帧再续，避免参考帧缺失。

        队列满时必须清空积压：旧包留在队列里，下一个关键帧照样挤不进来，
        于是整段 GOP 都在等待，检测会锁死在「每个 GOP 十几帧」的极低帧率
        （GOP 5 秒时就是 2 FPS，表现为框完全跟不上画面）。
        """
        if self._need_key and not key:
            return
        if key:
            # 关键帧是新的解码起点，先清掉积压的旧包，避免关键帧挤不进队列
            self._stat_key += 1
            self._drain_packets()
        try:
            self._packets.put_nowait((key, ts, data, mode, pts_sec))
            self._stat_fed += 1
            self._need_key = False
        except queue.Full:
            self._need_key = True
            self._drain_packets()

    def _drain_packets(self):
        while True:
            try:
                self._packets.get_nowait()
            except queue.Empty:
                return

    # ---------- 主码流 4K 连续硬解（供 OCR 裁高清 ROI） ----------
    def _request_4k_frame(self, target_ts: float) -> _FrameWait:
        """登记「需要一张内容时间≈target_ts 的 4K 帧」，由 4K 解码线程解到后交付。

        4K 硬解链路（重排 + 硬件流水）比解复用晚 ~0.3s：直接拿最新解出的帧会错开
        0.3~0.4s，快车车牌被裁偏；这里按检测帧时间戳等对应 4K 帧，误差 ≤1 帧。
        """
        w = _FrameWait(target_ts)
        with self._ocr4k_lock:
            latest = self._ocr4k_latest
            # 4K 解码已经跑过目标时刻（检测帧过旧）：历史帧已被覆盖，无法再取
            if latest is not None and float(latest[0]) > float(target_ts) + 0.08:
                w.cancel()
            else:
                self._ocr4k_waiters.append(w)
        return w

    def _feed_ocr4k(self, key: bool, data: bytes, ts: float, mode: str,
                    pts_sec: float | None = None):
        if not self._ocr4k_active:
            return
        q = self._ocr4k_q
        if self._ocr4k_need_key and not key:
            return
        if key:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        try:
            q.put_nowait((key, data, ts, mode, pts_sec))
            self._ocr4k_need_key = False
        except queue.Full:
            # 解码暂时跟不上：丢到下一个关键帧再续，避免 stale 包积压
            self._ocr4k_dropped += 1
            self._ocr4k_need_key = True
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def _ocr4k_loop(self):
        """持续硬解主码流（如 YouTube 4K AV1），保存最近一帧（留在硬件缓冲）供 OCR 裁剪。"""
        from av.codec.hwaccel import HWAccel
        codec_name = self._hi_codec
        dec_name = {"av1": "av1_rkmpp", "vp9": "vp9_rkmpp",
                    "h264": "h264_rkmpp", "hevc": "hevc_rkmpp"}.get(codec_name, "")
        if not dec_name:
            return
        ctx = None
        logged_first = False
        log.info("主码流高清裁剪解码启动：%s %dx%d", codec_name, self._src_w, self._src_h)
        while not self.stop_event.is_set():
            if ctx is None:
                try:
                    hw = HWAccel("rkmpp", allow_software_fallback=False, is_hw_owned=True)
                    ctx = av.CodecContext.create(dec_name, "r", hwaccel=hw)
                    if codec_name in ("av1", "vp9") and self._hi_extradata:
                        try:
                            ctx.extradata = self._hi_extradata
                        except Exception:
                            pass
                except Exception as exc:
                    log.debug("4K 裁剪解码器创建失败: %s", exc)
                    ctx = None
                    self._ocr4k_need_key = True
                    time.sleep(0.2)
                    continue
            try:
                key, data, _ts, mode, pts_sec = self._ocr4k_q.get(timeout=0.2)
            except queue.Empty:
                continue
            payload = data
            if mode == "avcc":
                payload = self._avcc_to_annexb(data)
                if key and self._hi_head:
                    payload = self._hi_head + payload
            pkt = av.Packet(payload)
            if pts_sec is not None:
                try:
                    pkt.pts = int(round(pts_sec * 1_000_000))
                    pkt.time_base = Fraction(1, 1_000_000)
                except Exception:
                    pass
            try:
                frames = ctx.decode(pkt)
            except Exception as exc:
                log.debug("4K 裁剪解码异常，重建解码器: %s", exc)
                try:
                    ctx.close()
                except Exception:
                    pass
                ctx = None
                self._ocr4k_need_key = True
                continue
            if not frames:
                continue
            for fr in frames:
                fts = None
                try:
                    origin = self._pts_origin
                    if fr.pts is not None and origin is not None:
                        fb = float(fr.pts * (fr.time_base or Fraction(1, 1_000_000)))
                        fts = float(origin[1]) + (fb - float(origin[0]))
                except Exception:
                    fts = None
                if fts is None:
                    fts = float(_ts or time.time())
                # 不在 _ocr4k_latest 里长期持有硬解帧（会占用 MPP 缓冲池拖慢 4K 解码）
                to_fulfill = []
                with self._ocr4k_lock:
                    self._ocr4k_latest = (fts, None)
                    if self._ocr4k_waiters:
                        now_w = time.time()
                        keep = []
                        for w in self._ocr4k_waiters:
                            if w.frame is not None:
                                continue
                            if fts >= w.target_ts - 0.025:
                                to_fulfill.append(w)
                            elif now_w - w.created > 2.0:
                                w.cancel()
                            else:
                                keep.append(w)
                        self._ocr4k_waiters = keep
                if to_fulfill:
                    # 立刻把硬解帧下载成 yuv420p（~25ms）并释放硬件缓冲：
                    # 等待 OCR 线程裁图期间不再占住解码器缓冲池
                    try:
                        if getattr(fr.format, "name", "") == "yuv420p":
                            cpu_fr = fr
                        else:
                            cpu_fr = fr.reformat(format="yuv420p")
                    except Exception as exc:
                        log.debug("4K 帧转 yuv420p 失败: %s", exc)
                        cpu_fr = None
                    for w in to_fulfill:
                        if cpu_fr is None:
                            w.cancel()
                        else:
                            w.fulfill(fts, cpu_fr)
                self._ocr4k_decoded += 1
                if not logged_first:
                    logged_first = True
                    log.info("主码流高清裁剪解码首帧：%dx%d frame_ts=%.2f pts=%s",
                             fr.width, fr.height, fts, fr.pts)
        if ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass

    # ---------- 解码 ----------
    def _create_decoder(self, name: str = "", annexb_head: bytes = b""):
        """创建检测用解码器：优先 RKMPP 硬解（VPU），不可用/失败回退 PyAV 软解。"""
        name = name or self._codec_name or ("h264" if self._cfg["codec"].startswith("avc1") else "hevc")
        head = annexb_head or self._annexb_head
        if not self._hw_decode_failed:
            try:
                from . import hwdecode
                hw_ctx = hwdecode.make_decoder(name)
                if hw_ctx is not None:
                    log.info("检测解码使用 RKMPP 硬件解码（%s_rkmpp）", name)
                    return hw_ctx, True
            except Exception as exc:
                log.warning("RKMPP 硬解创建失败，回退软解: %s", exc)
                self._hw_decode_failed = True
        ctx = av.CodecContext.create(name, "r")
        # 默认按核数开线程，1080p 软解根本用不上；换源时这些线程
        # 不会立刻回收，越积越多会把 GIL 抢爆，检测帧率随之崩掉。
        ctx.thread_count = 2
        ctx.thread_type = "SLICE"
        if head:
            try:
                ctx.extradata = head
            except Exception:
                pass
        return ctx, False

    def _decode_loop(self):
        """只服务检测：解码并缩到缩略尺寸，不进主链路。

        边缘 NPU 设备 + 高分辨率网络源时，检测单独解一路低分辨率流
        （_decode_lowres_loop）；该路失败会自动回退主码流解码（_decode_main_loop）。
        """
        if self._dual_active and self._det_url:
            try:
                self._decode_lowres_loop()
            except Exception as exc:
                if not self.stop_event.is_set():
                    log.warning("低分辨率检测流异常，回退主码流解码: %s", exc)
            if self.stop_event.is_set():
                return
            # 检测流换了（低清流不可用）：原生引擎按流尺寸做的映射已不适用，释放后按主码流重建
            self._release_fastdet()
            self._fast_failed = False
            self._dual_active = False
            self._need_key = True
            self._dec_mode = ""
            self._dec_logged = False
            log.info("检测解码回退主码流")
        self._decode_main_loop()

    def _decode_lowres_loop(self):
        """检测单独解一路低分辨率流（如 1080p H.264），显示端仍透传 4K 原始码流。

        时间轴与主码流共用 _pts_origin（显示时间戳）：检测流晚于主码流启动、
        落后显示进度时不等待直接追上，超前时按显示时间轴节流，保证送检帧与
        浏览器正在显示的画面对齐。
        """
        from . import hwdecode

        opts = hwdecode.av_options(self._det_url, "web")
        container = av.open(self._det_url, options=opts)
        ctx = None
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            cc = stream.codec_context
            name = (cc.name or "").lower()
            self._det_w = int(cc.width or 0)
            self._det_h = int(cc.height or 0)
            try:
                _df = float(stream.average_rate) if stream.average_rate else 0.0
            except Exception:
                _df = 0.0
            self._det_fps = _df if 5.0 <= _df <= 61.0 else 30.0
            self._det_has_b = 1 if getattr(cc, "has_b_frames", 0) else 0
            if self._det_has_b:
                log.warning("检测流 %s %dx%d 含 B 帧（重排会多等约 1 帧≈%.0fms）；"
                            "RTSP 摄像头请在编码设置里关闭 B 帧（B 帧数=0）",
                            name, self._det_w, self._det_h, 1000.0 / max(self._det_fps, 1.0))
            elif name:
                log.info("检测流 %s %dx%d 无 B 帧", name, self._det_w, self._det_h)
            extra = bytes(cc.extradata or b"")
            if name == "vp9":
                mode = "raw"
                head = b""
            else:
                mode = "avcc" if extra[:1] == b"\x01" else "annexb"
                head = _annexb_from_avcc(extra) if mode == "avcc" else b""
            # 先试建原生零拷贝引擎：成功则由它独占这路 H.264 硬解（同一路再开第二个
            # PyAV/MPP 解码会话会争用 VPU，实测原生推理会拿不到有效帧）
            if self._fast_cfg is not None:
                try:
                    self._fast_init(self._detector, name, int(cc.width or 0), int(cc.height or 0))
                except Exception as exc:
                    log.debug("原生检测管线初始化跳过: %s", exc)
            ctx = None
            hw_active = False
            if self._fast is None:
                ctx, hw_active = self._create_decoder(name, head)
                self._dec_mode = "rkmpp-lowres" if hw_active else "soft-lowres"
            else:
                self._dec_mode = "native-lowres"
            log.info("检测解码器就绪: 低分辨率流 %s %dx%d（%s）", name, cc.width, cc.height,
                     self._dec_mode)
            # 等显示时间轴基准就绪（主码流首个带 PTS 的包到达后写入）
            deadline = time.time() + 8.0
            while (not self.stop_event.is_set() and self._pts_origin is None
                   and time.time() < deadline):
                time.sleep(0.02)
            # 送检节拍：按包序号推进的单调时间轴（B 帧流包 PTS 是解码顺序、会前后跳，
            # 若按单包 PTS 节流，后面的 P 帧会被等很久，前面的 B 帧也被压着不送解码器，
            # 凭空多出 1~3 帧解码延迟；按序号节拍送包，解码器可按到达顺序连续出帧）
            t_pace = None
            frame_dt = 1.0 / max(1.0, float(self._det_fps or 30.0))
            for packet in container.demux(stream):
                if self.stop_event.is_set():
                    break
                data = bytes(packet) if packet.size else b""
                if not data:
                    continue
                pts_sec = None
                try:
                    tb = packet.time_base or stream.time_base
                    if packet.pts is not None and tb:
                        pts_sec = float(packet.pts * tb)
                except Exception:
                    pts_sec = None
                key = bool(packet.is_keyframe)
                origin = self._pts_origin
                ts = time.time()
                if pts_sec is not None and origin is not None:
                    ts = origin[1] + (pts_sec - origin[0])
                    # 检测空闲时允许解码最多超前 0.12s（约 1~7 帧），避免等满整帧间隔；
                    # 检测忙时按播放时间轴节流，但用 _cond.wait 等待（检测完成会 notify）：
                    # 否则解码线程睡到下一帧到点才醒来，检测线程白等最多 16ms 拉低帧率。
                    if t_pace is None:
                        t_pace = ts
                    else:
                        t_pace += frame_dt
                    # 长时间运行按真实包显示时间纠偏，避免平均帧率误差累积导致节拍漂移
                    if t_pace < ts - 0.25 or t_pace > ts + 0.25:
                        t_pace = ts
                    while not self.stop_event.is_set():
                        wait = t_pace - time.time()
                        if wait <= 0:
                            break
                        with self._cond:
                            if not self._detect_busy and wait <= 0.12:
                                break
                            self._cond.wait(timeout=min(wait, 1.0))
                payload = data
                if mode == "avcc":
                    payload = self._avcc_to_annexb(data)
                    if key and head:
                        payload = head + payload
                if self._fast_rebuilding:
                    # 原生引擎热重建中（旧引擎已关闭）：丢包等新引擎就绪，避免 ctx.decode(None)
                    time.sleep(0.005)
                    continue
                eng = self._fast
                if eng is not None:
                    pts_ms = int(round(ts * 1000.0))
                    try:
                        if eng.push_frame(payload, pts_ms, key) == 0:
                            self._stat_frames += 1
                            self._mark_feed(pts_ms)
                    except Exception:
                        pass
                    continue
                if ctx is None:
                    # 原生引擎已关闭且未恢复（如热重建失败回退）：补建 Python 解码器
                    ctx, hw_active = self._create_decoder(name, head)
                    self._dec_mode = "rkmpp-lowres" if hw_active else "soft-lowres"
                    log.info("检测解码器切换: %s（%s）", name, self._dec_mode)
                p = av.Packet(payload)
                if pts_sec is not None:
                    try:
                        p.pts = int(round(pts_sec * 1_000_000))
                        p.time_base = Fraction(1, 1_000_000)
                    except Exception:
                        pass
                t0 = time.perf_counter()
                frames = ctx.decode(p)
                _timer_decode.add("解码", time.perf_counter() - t0)
                if not frames:
                    continue
                self._stat_frames += len(frames)
                packet_ts = ts
                try:
                    last = frames[-1]
                    if last.pts is not None and last.time_base and origin is not None:
                        fb = float(last.pts * last.time_base)
                        packet_ts = origin[1] + (fb - origin[0])
                except Exception:
                    pass
                self._consume_frames(frames, packet_ts)
        finally:
            if ctx is not None:
                try:
                    ctx.close()
                except Exception:
                    pass
            container.close()

    def _consume_frames(self, frames, packet_ts: float):
        """把解码出来的帧缩成模型输入并交给检测线程（检测线程忙时跳过缩放）。"""
        for frame in frames:
            with self._frame_lock:
                self._last_frame = frame
            if self._fast is not None:
                # 原生管线自己解码/缩放/推理，这里只保留原始帧供车牌 OCR 与远景 ROI 使用
                with self._frame_lock:
                    self._detect_av = (packet_ts, frame)
                continue
            # 低清检测流（≤1080p）缩放只要 ~5ms，检测忙时也照常缩放：这样检测一完成
            # 就能立刻拿到最新帧，不必等下一个码流帧（16ms 后）才被唤醒，帧率不再被
            # 码流帧间隔砍半（60fps 流原先只能跑 30fps）。高分辨率主码流缩放开销太大，
            # 仍跳过让解码线程追上码流，避免队列积压让被检测帧越来越旧。
            with self._cond:
                busy = self._detect_busy
            if busy and getattr(frame, "width", 0) > 1920:
                continue
            t0 = time.perf_counter()
            try:
                # 直接缩到模型输入尺寸（如 416/320），避免先缩到 640 再由 letterbox 二次缩放；
                # 模型热更新改变 imgsz 后这里也会自动跟随。
                width = int(getattr(self._detector, "imgsz", 0) or DETECT_WIDTH)
                width = max(2, width // 2 * 2)
                height = max(2, int(self._src_h * width / max(1, self._src_w)) // 2 * 2)
                arr = _frame_to_bgr(frame, width, height)
            except Exception as exc:
                self._stat_fmt_err += 1
                self._stat_fmt_err_msg = f"{type(exc).__name__}: {exc}"[:200]
                if self._stat_fmt_err <= 3:
                    log.warning("检测缩放/转 BGR 失败: %s", exc)
                continue
            _timer_decode.add("缩放转BGR", time.perf_counter() - t0)
            with self._cond:
                # 顺序上新帧覆盖旧帧，保证送给检测的总是最新的那一帧
                self._latest = (packet_ts, np.ascontiguousarray(arr))
                self._cond.notify()
            with self._frame_lock:
                self._detect_av = (packet_ts, frame)

    def _decode_main_loop(self):
        """主码流解码（单流模式，或低分辨率检测流失败后的回退路径）。"""
        self._det_w, self._det_h = int(self._src_w or 0), int(self._src_h or 0)
        self._det_fps = float(self._fps or 30.0)
        ctx = None
        hw_active = False
        while not self.stop_event.is_set():
            try:
                key, ts, data, mode, pts_sec = self._packets.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._fast_rebuilding:
                # 原生引擎热重建中：丢弃旧包，避免重建用的 _fast_init 被抢占或喂给已关闭的引擎
                continue
            packet = None
            frames = []
            try:
                if ctx is None and self._fast is None:
                    # 先试原生零拷贝引擎（独占 MPP 硬解）；失败再创建 PyAV 解码器
                    if self._fast_cfg is not None and not self._fast_failed:
                        try:
                            self._fast_init(self._detector, self._codec_name or "",
                                            int(self._src_w or 0), int(self._src_h or 0))
                        except Exception as exc:
                            log.debug("原生检测管线初始化跳过: %s", exc)
                    if self._fast is None:
                        ctx, hw_active = self._create_decoder()
                        self._dec_mode = "rkmpp" if hw_active else "soft"
                    else:
                        self._dec_mode = "native"
                    if not self._dec_logged:
                        self._dec_logged = True
                        log.info("检测解码器就绪: %s（%s）", self._codec_name or self._cfg.get("codec"),
                                 self._dec_mode)
                payload = data
                if mode == "avcc":
                    # avcc 长度前缀 → annexb 起始码，并给关键帧补 SPS/PPS
                    payload = self._avcc_to_annexb(data)
                    if key and self._annexb_head:
                        payload = self._annexb_head + payload
                eng = self._fast
                if eng is not None:
                    pts_ms = int(round(ts * 1000.0))
                    try:
                        if eng.push_frame(payload, pts_ms, key) == 0:
                            self._stat_frames += 1
                            self._mark_feed(pts_ms)
                    except Exception:
                        pass
                    continue
                t0 = time.perf_counter()
                packet = av.Packet(payload)
                if pts_sec is not None:
                    # 给包打上 PTS：解码器输出帧才会自带显示时间戳（B 帧重排后
                    # 才是对的那一帧），否则帧的 pts 全是 None，没法按显示时刻对齐
                    try:
                        packet.pts = int(round(pts_sec * 1_000_000))
                        packet.time_base = Fraction(1, 1_000_000)
                    except Exception:
                        pass
                frames = ctx.decode(packet)
                _timer_decode.add("解码", time.perf_counter() - t0)
                # 先按「本包时间戳」记下，下面再用帧 pts 修正
                packet_ts = ts
                # 解码器有重排缓冲：这次吐出的帧可能是前几包送进来的，取最后一帧
                # 自带的 pts 按同一条 PTS→挂钟 换算算回显示时刻，否则会把旧帧当成
                # 当前包时刻（检测结果滞后/错位几帧，表现为框跟在车后面）。
                if frames:
                    self._stat_frames += len(frames)
                    try:
                        last = frames[-1]
                        origin = self._pts_origin
                        if last.pts is not None and last.time_base and origin:
                            fb = float(last.pts * last.time_base)
                            packet_ts = origin[1] + (fb - origin[0])
                    except Exception:
                        pass
            except Exception as exc:
                self._stat_dec_err += 1
                msg = f"{type(exc).__name__}: {exc}"[:200]
                self._stat_dec_err_msg = msg
                if self._stat_dec_err <= 3 or self._stat_dec_err % 200 == 0:
                    log.warning("检测解码失败（第 %d 次，%s）：%s", self._stat_dec_err,
                                "硬解" if hw_active else "软解", msg)
                if ctx is not None:
                    # 硬解失败回退软解；软解也失败同样销毁重建，否则一个坏上下文会
                    # 一直抛异常、一帧都解不出来（表现为检测 0 FPS）
                    if hw_active:
                        self._hw_decode_failed = True
                        self._dec_mode = "soft"
                        log.warning("RKMPP 硬解解码异常，回退软解: %s", exc)
                    self._need_key = True
                    try:
                        ctx.close()
                    except Exception:
                        pass
                    ctx = None
                    hw_active = False
                else:
                    time.sleep(0.05)
                continue
            # 解不出帧时（B 帧乱序，旧帧还在解码器里）不能报「最新帧」时间戳
            if not frames:
                continue
            self._consume_frames(frames, packet_ts)

    @staticmethod
    def _avcc_to_annexb(data: bytes) -> bytes:
        out = bytearray()
        i, size = 0, len(data)
        while i + 4 <= size:
            length = int.from_bytes(data[i:i + 4], "big")
            i += 4
            if length <= 0 or i + length > size:
                break
            out += b"\x00\x00\x00\x01"
            out += data[i:i + length]
            i += length
        return bytes(out)

    # ---------- 检测 ----------
    def _detect_loop(self, detector):
        from .tracker import Tracker
        _pin_current_thread_big()
        self._detector = detector
        if self._det_reporter is None:
            self._det_reporter = threading.Thread(
                target=self._det_reporter_loop, daemon=True, name="det-sample-reporter")
            self._det_reporter.start()
        if self._plate_reporter is None:
            self._plate_reporter = threading.Thread(
                target=self._plate_reporter_loop, daemon=True, name="plate-sample-reporter")
            self._plate_reporter.start()
        # 小目标过滤：远景十几像素宽的噪声目标不建轨（详见 tracker.update）
        tracker = Tracker(min_vehicle_w=TRACK_MIN_CAR_W * self._src_w / 1920,
                          frame_size=(self._src_w, self._src_h))
        # 低频画面运动估计：相机运动补偿（CMC）+ 检测间隙光流补帧。
        # 独立线程采样降采样灰度帧，检测热路径只读相机速度/按需查局部光流。
        if MOTION_ENABLED and (CMC_ENABLED or FLOW_ENABLED) and self._motion is None:
            try:
                motion = MotionTracker(self._src_w or 1920, self._src_h or 1080)
                tracker.motion = motion
                self._motion = motion
                self._motion_thread = threading.Thread(
                    target=self._motion_loop, args=(motion,),
                    daemon=True, name="camera-motion")
                self._motion_thread.start()
                log.info("运动估计已启用（CMC + 检测间隙光流补帧，采样 %.0fms）",
                         MOTION_SAMPLE_INTERVAL * 1000)
            except Exception as exc:
                log.warning("运动估计初始化失败，回退纯卡尔曼外推: %s", exc)
                self._motion = None
        # 模拟雷达（同协议）跟随画面车辆：活动车辆轨迹 + 检测器弱检出车辆
        radar_mod.manager.set_live_provider(
            radar_mod.make_track_provider(tracker, lambda: detector.last_weak))
        last_ts = 0.0
        fps = 0.0
        fps_window = WindowFps(1.0)
        _calls = 0
        while not self.stop_event.is_set():
            t_wait = time.perf_counter()
            self._reload_fast_if_needed(detector)
            fast = self._fast
            frame = None
            det_w = det_h = 0
            cost_ms = 0.0
            feed_t_cur = 0.0
            if fast is not None:
                # 原生零拷贝管线（MPP 解码→RGA→RKNN 双缓冲→C++ 后处理）直接取结果
                get_res = None
                try:
                    get_res = fast.get_latest_boxes(50)
                except Exception as exc:
                    if self._stat_det_err <= 3:
                        log.warning("原生检测等待结果异常: %s", exc)
                if self.stop_event.is_set():
                    break
                _timer_detect.add("等帧", time.perf_counter() - t_wait)
                if get_res is None:
                    new_fps = fps_window.poll()
                    self._cur_fps = new_fps
                    if new_fps != fps:
                        fps = new_fps
                        state.set_status(detect_fps=round(fps, 1), fps=round(fps, 1))
                    continue
                try:
                    _ready = float(fast.last_ready_ms() or 0.0)
                    if _ready > 0.0:
                        _pick = time.perf_counter() * 1000.0 - _ready
                        if 0.0 <= _pick <= 1000.0:
                            self._ema_timing("pick_wait_ms", _pick)
                except Exception:
                    pass
                ts = get_res.pts_ms / 1000.0
                boxes = get_res.boxes
                det_w = int(get_res.src_w or self._fast_w)
                det_h = int(get_res.src_h or self._fast_h)
                feed_t_cur = self._feed_wall.pop(int(get_res.pts_ms), 0.0) or 0.0
                if feed_t_cur:
                    self._ema_timing("engine_ms", (time.time() - feed_t_cur) * 1000.0)
            else:
                with self._cond:
                    if self._latest is None:
                        self._cond.wait(0.2)
                        new_fps = fps_window.poll()
                        self._cur_fps = new_fps
                        if new_fps != fps:
                            fps = new_fps
                            state.set_status(detect_fps=round(fps, 1), fps=round(fps, 1))
                        continue
                    ts, frame = self._latest
                    self._latest = None
                _timer_detect.add("等帧", time.perf_counter() - t_wait)
                det_h, det_w = frame.shape[:2]
            if ts == last_ts:
                continue
            last_ts = ts
            with self._cond:
                self._detect_busy = True
            self._tracker = tracker

            t_prep = time.perf_counter()
            frame_ok = False
            try:
                t0 = time.perf_counter()
                self._detect_stage = "detect"
                if fast is not None:
                    # C++ 后处理已经完成阈值粗筛/反量化/NMS，这里只做项目级过滤与弱检出归类
                    st = fast.sample_stats() if hasattr(fast, "sample_stats") else None
                    if st is None:
                        st = fast.stats()
                    self._sample_cpp_stats(st)
                    if isinstance(st, dict):
                        cost_ms = (float(st.get("run_ms") or 0.0)
                                   + float(st.get("post_ms") or 0.0))
                    else:
                        cost_ms = float(st[_CPP_SAMPLE_IDX["cost_ms"]])
                    flat = getattr(get_res, "flat", None)
                    fmt_res = None
                    if flat is not None and hasattr(fast, "format_flat"):
                        try:
                            fmt_res = fast.format_flat(det_w, det_h, self.conf)
                        except Exception:
                            fmt_res = None
                    if fmt_res is not None:
                        # C++ 结果整理：过滤/中文名/限高/去重一次完成，直接得到检测框列表
                        detections, weak_fmt = fmt_res
                        if cost_ms is not None:
                            detector._watch_edge_latency(float(cost_ms))
                            detector.last_infer_ms = round(float(cost_ms), 1)
                        detector.last_weak = weak_fmt
                        detector.last_pred_count = int(get_res.flat_count)
                        detector.last_keep_count = len(detections)
                    else:
                        if flat is not None:
                            # 零拷贝视图：整块 C 侧转成 Python 标量列表，省去逐框 DetectBox/tuple
                            n = int(get_res.flat_count)
                            rows = flat[:n].tolist() if n > 0 else []
                            preds = [(int(r[5]), r[4], (r[0], r[1], r[2], r[3])) for r in rows]
                        else:
                            preds = [(int(b.cls_id), float(b.score), (b.x1, b.y1, b.x2, b.y2))
                                     for b in boxes]
                        detections = detector.format_edge_preds(preds, det_w, det_h, self.conf,
                                                                cost_ms=cost_ms)
                else:
                    detections = detector.detect(frame, conf=self.conf)
                    cost_ms = (time.perf_counter() - t0) * 1000.0
                _timer_detect.add("YOLO检测", time.perf_counter() - t0)
                self._detect_stage = "far"
                # 远景补检（ROI 裁切 / 大模型定期）：每 interval 秒在原始检测帧上跑一次，
                # 补上小输入模型看不清的远处小目标，结果并入同一帧的检测列表统一跟踪
                if self._far_cfg is not None and time.time() >= self._far_next:
                    t_far = time.perf_counter()
                    fdets = self._far_detect_once(detector, detections, ts)
                    if fdets:
                        detections = detections + fdets
                    _timer_detect.add("远景检测", time.perf_counter() - t_far)
                self._detect_stage = "track"
                weak = detector.last_weak
                now_t = time.time()
                # 低成本预筛后交给后台线程：只在存在弱检出/低置信框/漏检时入队，
                # 避免在检测热路径上等待 4K 关键帧抓图与上传（保持在后台线程完成）
                if now_t - self._det_submit_at >= 0.3:
                    maybe = bool(weak) or not detections or any(
                        float(d.get("conf") or 0.0) < 0.9 for d in detections)
                    if maybe:
                        self._det_submit_at = now_t
                        self._queue_det_report(detections, weak, det_w, det_h, ts)
                _calls += 1
                if _calls == 1:
                    log.info("检测首帧 %dx%d 设备 %s 耗时 %.0fms%s", det_w, det_h,
                             detector.device, cost_ms,
                             "（原生零拷贝管线）" if fast is not None else "")
                scale_x = self._src_w / max(1, det_w)
                scale_y = self._src_h / max(1, det_h)
                for det in detections:
                    x, y, w, h = det["bbox"]
                    det["bbox"] = [x * scale_x, y * scale_y, w * scale_x, h * scale_y]
                self._ema_timing("py_prep_ms", (time.perf_counter() - t_prep) * 1000.0)

                now = time.time()
                t0 = time.perf_counter()
                t_upd = time.perf_counter()
                tracker.update(detections, now, ts=ts)
                self._ema_timing("trk_upd_ms", (time.perf_counter() - t_upd) * 1000.0)
                self._dbg_tracks = len(tracker.tracks)
                # 雷达目标按地面位置匹配到活动车辆轨迹，挂上雷达 ID/距离/速度
                t_rad = time.perf_counter()
                try:
                    radar_mod.manager.match_tracker(tracker, ts)
                except Exception:
                    log.debug("雷达匹配失败", exc_info=True)
                self._ema_timing("radar_ms", (time.perf_counter() - t_rad) * 1000.0)
                # 按设备负载自适应调整 OCR 间隔（仅轻量化档位生效），避免 OCR 抢 NPU/CPU
                if now - self._adapt_at >= 5.0:
                    self._adapt_at = now
                    self._adapt_ocr_gap()
                # 车牌裁图开销不小；按设备档位策略限频提交，
                # 避免检测线程被 OCR 预处理拖慢而让框更滞后
                ocr_due = now >= self._ocr_next
                if not ocr_due and now >= self._ocr_reloc_next:
                    # 已读好车牌但车身框缩放/视角已变（plate_stale）的车辆：只做轻量
                    # 车牌定位刷新相对位置，不等完整 OCR 间隔（最长 3s），否则车快速
                    # 驶近/转弯时黄框一直停在旧相对位置，看着跟不上车
                    if self._needs_plate_reloc(tracker, now):
                        ocr_due = True
                        self._ocr_reloc_next = now + PLATE_RELOC_SCAN_SEC
                spread_due = False
                if not ocr_due and self._ocr_spread_at > 0.0 and now >= self._ocr_spread_at:
                    # 上一帧的 OCR 轮次只排了 1 辆，还有积压：本帧继续排下一辆
                    ocr_due = True
                    spread_due = True
                    self._ocr_spread_at = 0.0
                if ocr_due:
                    if not spread_due:
                        self._ocr_next = now + self._ocr_gap
                    t_ocr = time.perf_counter()
                    queued = self._queue_ocr(tracker, ts, limit=OCR_MAX_ENQUEUE_PER_FRAME)
                    self._ema_timing("ocrq_ms", (time.perf_counter() - t_ocr) * 1000.0)
                    if queued:
                        # 仍有待排车辆的话下一帧继续（限制单帧入队数量，摊平 OCR 尖峰）
                        self._ocr_spread_at = now
                _timer_detect.add("跟踪+排队", time.perf_counter() - t0)
                self._ema_timing("py_track_ms", (time.perf_counter() - t0) * 1000.0)

                # 真实窗口帧率：窗口内完成检测的帧数 / 窗口真实时长，
                # 不再用 1/dt EWMA（结果脉冲式到达会把瞬时帧率放大到上百）
                fps = fps_window.tick()
                self._cur_fps = fps

                t0 = time.perf_counter()
                # active_only：只留正在跟踪的目标。失活的老轨迹（age 到几秒、框凝固）
                # 不占 push 带宽，/api/targets 也不会把死框当活目标返回
                # 与轨迹时间戳同一套码流时钟（ts），不能混用墙钟 now：
                # 混用会让 age/外推时长失真，框被多推一截甚至悬在空处。
                targets = Pipeline._snapshot(tracker, ts, active_only=True)
                self._last_detect_ts = max(self._last_detect_ts, ts)
                # 用被检测帧的时间戳，前端按帧对齐时不会整体滞后一个检测周期
                state.update_frame(None, None, targets, fps, self._src_w, self._src_h, ts=ts)
                _timer_detect.add("快照推送", time.perf_counter() - t0)
                self._ema_timing("py_snap_ms", (time.perf_counter() - t0) * 1000.0)
                self._ema_timing("py_track_snap_ms", (time.perf_counter() - t_prep) * 1000.0)
                state.set_status(fps=round(fps, 1), detect_fps=round(fps, 1),
                                 elapsed=round(now - self._start_ts, 1))
                self._stat_det_loops += 1
                self._detect_stage = "done"
                frame_ok = True
            except Exception as exc:
                # 检测线程不能因单帧异常退出（否则后面全是 0 FPS），记录后继续下一帧
                self._stat_det_err += 1
                self._stat_det_err_msg = f"{self._detect_stage}: {type(exc).__name__}: {exc}"[:200]
                if self._stat_det_err <= 3:
                    log.exception("检测循环异常（第 %d 次）: %s", self._stat_det_err, exc)
            finally:
                with self._cond:
                    self._detect_busy = False
                    # 唤醒等待检测空闲的解码线程，立即解码/缩放下一帧
                    self._cond.notify_all()
            # 检测完立刻按当前播放进度推一次，不用等下一帧码流
            try:
                t_push = time.perf_counter()
                self.predict_and_push()
                if frame_ok:
                    self._ema_timing("py_push_ms", (time.perf_counter() - t_push) * 1000.0)
                    # 端到端延迟：码流送检 → 坐标推送完成（含解码/推理/跟踪）；
                    # 原生路径用送检时间戳实算，非原生退回码流时间戳近似
                    if feed_t_cur:
                        self._ema_timing("lag_ms", (time.time() - feed_t_cur) * 1000.0)
                    else:
                        self._ema_timing("lag_ms", (time.time() - ts) * 1000.0)
            except Exception as exc:
                if self._stat_det_err <= 3:
                    log.warning("检测结果推送异常: %s", exc)

    def predict_and_push(self):
        """把跟踪结果外推到「码流已经发到的时刻」，供 /ws/targets 推送。

        检测只有 5~7 fps（YOLO 单帧 150ms），被检测帧的 ts 比解复用线程刚发出的包
        旧 200~400ms；浏览器显示的正是这些刚发出的包。以前只外推到两次检测的中点，
        于是框稳定落在车后面——行车画面里所有目标一起沿运动方向反向偏移，车越快偏
        得越多。这里直接外推到 self._stream_ts，前端拿到的基本就是「正在显示的这一刻」。
        """
        tracker = self._tracker
        if tracker is None:
            return
        # 时间基准必须和码流时间戳（_relay_loop 里的 ts）同一套：_last_detect_ts 是
        # 码流时间，push_h264 打给浏览器的也是码流时间，前端 relayFrameTs 取的就是
        # 它。不能拿 time.time() 兜底——墙钟和码流时间起点可能差 1 秒以上，混在
        # 一起会让外推时刻整体错位。
        last = self._last_detect_ts
        if last <= 0:
            return
        target = self._stream_ts if self._stream_ts > last else last
        # 外推上限：检测断档（遮挡/漏检）时不能按旧速度一路推下去，否则出画前
        # 会留下一个飞出去的幽灵框。正常检测周期下这个上限够覆盖整段滞后。
        target = min(target, last + PUSH_EXTRAP_MAX_SEC)
        # 同一目标时刻已推送过就不重复入历史（同步缓冲下 target 落在检测时刻，
        # 解复用线程 12Hz 的推送与检测线程会落到同一个 ts）
        if abs(target - self._last_push_target) < 1e-4:
            return
        self._last_push_target = target
        try:
            # 活动轨迹外推前先批量算光流（一次 LK 喂全部目标），避免推送线程逐条重建金字塔
            try:
                tracker.prefetch_flow(target)
            except Exception:
                pass
            targets = Pipeline._snapshot(tracker, target, active_only=True,
                                         max_extrap=PUSH_EXTRAP_MAX_SEC)
            # 断档目标不下发：框要么被外推停在错误位置，要么恢复检测时瞬移回来
            targets = [t for t in targets if float(t.get("age") or 0.0) <= PUSH_VISIBLE_AGE]
            state.update_wall_targets(targets, target)
            # 自动校准指标：外推过久（幽灵框风险）的目标占比 + 外推上限截断导致的推送滞后
            try:
                at = self._autotuner
                if at is not None:
                    ghost_thr = max(0.10, float(PUSH_EXTRAP_MAX_SEC) * 0.6)
                    n_ghost = sum(1 for t in targets
                                  if float(t.get("age") or 0.0) > ghost_thr)
                    push_lag_ms = max(0.0, self._stream_ts - target) * 1000.0
                    at.record_push(len(targets), n_ghost, push_lag_ms)
            except Exception:
                pass
            self._last_push_at = time.time()
        except Exception as exc:
            log.debug("外推推送失败: %s", exc)

    def _needs_plate_reloc(self, tracker, now: float) -> bool:
        """是否有「已读好车牌、但车身框缩放/视角已变（plate_stale）」的车辆需要刷新车牌位置。

        这类车辆只需轻量车牌定位（不跑 CRNN），不必等完整 OCR 间隔；刚做过一轮
        识别（重试间隔内）的跳过，避免密集重复抢 NPU。
        """
        min_w = OCR_MIN_CAR_W * self._src_w / 1920
        for t in tracker.tracks.values():
            try:
                if not (t.active and t.confirmed and t.cls in _VEHICLE_LIKE):
                    continue
                if not (t.plate_valid and t.plate_conf >= PLATE_GOOD_CONF):
                    continue
                if t.bbox[2] < min_w:
                    continue
                if now - float(t.ocr_last or 0.0) < _ocr_retry_interval(t):
                    continue
                if plate_stale(t):
                    return True
            except Exception:
                continue
        return False

    def _queue_ocr(self, tracker, ts=None, limit=None):
        """从原始分辨率帧裁车辆区域：缩略图裁出来的字太小，OCR 读不出。

        优先用与当前被检测帧同时间戳的原始帧，避免用更新的帧导致快车位置错位。
        limit 控制本次最多入队的车辆数（默认按设备策略 ocr_batch）；返回实际入队数。
        """
        if self._plate is None:
            return 0
        now = time.time()
        tracks = tracker.vehicles_needing_ocr(
            max_attempts=OCR_MAX_ATTEMPTS, min_good_conf=PLATE_GOOD_CONF,
            good_cooldown=OCR_GOOD_COOLDOWN_SEC, now=now,
        )
        if not tracks:
            return 0
        min_w = OCR_MIN_CAR_W * self._src_w / 1920
        # 太小的车（车牌不足 40 像素）先不算尝试次数，等开近了再识别；
        # 同一辆车按间隔重试（连续失败按尝试次数退避），避免占满 OCR 队列。
        pending = [t for t in tracks
                   if t.bbox[2] >= min_w
                   and now - t.ocr_last >= _ocr_retry_interval(t)]
        if not pending:
            return 0
        batch = self._ocr_batch if limit is None else max(1, min(self._ocr_batch, int(limit)))
        # 优先近车（车身大、车牌更可能读得出），减少无效 OCR 占用 NPU
        pending.sort(key=lambda t: t.bbox[2], reverse=True)
        # 4K 裁剪：OCR 队列已有积压时不再取新帧，避免拖着一批过期高帧存图
        if self._ocr4k_active and self._plate is not None and self._plate.backlog() >= 4:
            return 0
        vf = None
        snap_ts = None
        use_4k_frame = False
        req4k = None
        if self._ocr4k_active and self._ocr4k_decoded > 0:
            # 4K 硬解有 ~0.3s 流水延迟：不在检测线程里等，只登记目标时刻，
            # 由 OCR 线程在裁图前等待 4K 解码线程解出对应的那一帧
            req4k = self._request_4k_frame(float(ts))
            use_4k_frame = True
            snap_ts = float(ts)
        # 原生引擎单流（本地文件 / RTSP / 1080p 源）路径：抓快照等帧 + 裁图都放到
        # OCR 线程里做，检测线程只登记任务。以前在检测线程同步等 _fast_snapshot(40ms)
        # 再裁图，每轮 OCR 都会卡住检测线程几十毫秒，密集车流下检测帧率骤降、外推
        # 距离变长，框就会整体偏移/偏大
        if not use_4k_frame and self._fast is not None:
            t_all = time.perf_counter()
            fast_w = int(self._fast_w or 0)
            coord_scale = 1.0
            if fast_w > 0 and self._src_w and fast_w != int(self._src_w):
                coord_scale = float(self._src_w) / float(fast_w)
            shared_fast = {"tried": False, "yuv": None, "snap_ts": None,
                           "fd": None, "fd_owner_taken": False, "yuv_tried": False}
            count = 0
            for track in pending:
                ref_bbox = list(track.bbox)
                vel = list(getattr(track, "vel", (0.0, 0.0)) or (0.0, 0.0))
                det_ts = float(getattr(track, "detect_ts", 0.0) or 0.0)
                # 车身尺寸变化速度：快照帧可能比检测帧新几十毫秒，框已放大/缩小；
                # 只平移不缩放会让车牌归一化位置按错尺寸计算（驶近/驶离时黄框偏移）
                wv = float(getattr(getattr(track, "_kf_w", None), "vel", 0.0) or 0.0)
                hv = float(getattr(getattr(track, "_kf_h", None), "vel", 0.0) or 0.0)
                stale = plate_stale(track)
                hint0 = None if stale else plate_hint(track)

                def _make_fast_prepare(ref_bbox=ref_bbox, vel=vel, det_ts=det_ts,
                                       wv=wv, hv=hv, hint0=hint0, coord_scale=coord_scale):
                    def _prepare_impl():
                        if not shared_fast["tried"]:
                            shared_fast["tried"] = True
                            # 零拷贝抓帧优先：取环形缓存槽位的 NV12 dma-buf fd，车辆裁图/车牌定位
                            # 直接交给 RGA，省掉整帧 memcpy + PyAV 转换（板端实测约 10~15ms/批）
                            info = self._grab_fast_fd(ts)
                            if info is not None:
                                shared_fast["fd"] = info
                                shared_fast["snap_ts"] = info["snap_ts"]
                            else:
                                vf2, snap_ts2 = self._fast_snapshot(90, min_ts=ts)
                                shared_fast["snap_ts"] = snap_ts2
                                shared_fast["yuv_tried"] = True
                                if vf2 is not None:
                                    try:
                                        fmt_name = getattr(vf2.format, "name", "")
                                        if fmt_name != "yuv420p":
                                            vf2 = vf2.reformat(format="yuv420p")
                                        shared_fast["yuv"] = vf2
                                    except Exception:
                                        shared_fast["yuv"] = None
                        snap_ts2 = shared_fast["snap_ts"]
                        dt = 0.0
                        if snap_ts2 and det_ts > 0:
                            _raw_dt = float(snap_ts2) - det_ts
                            dt = max(0.0, min(0.3, _raw_dt))
                            try:
                                self._ema_timing("ocr_dt_ms", abs(_raw_dt) * 1000.0)
                            except Exception:
                                pass
                        bb = list(ref_bbox)
                        if dt > 0:
                            w0, h0 = max(bb[2], 1.0), max(bb[3], 1.0)
                            cx0, cy0 = bb[0] + w0 * 0.5, bb[1] + h0 * 0.5
                            w1 = w0 + wv * dt
                            h1 = h0 + hv * dt
                            # 与 Tracker.predict_bbox 同限幅（±6%），防尺寸速度噪声拉变形
                            w1 = max(w0 * 0.94, min(w0 * 1.06, w1))
                            h1 = max(h0 * 0.94, min(h0 * 1.06, h1))
                            bb = [cx0 + vel[0] * dt - w1 * 0.5,
                                  cy0 + vel[1] * dt - h1 * 0.5, w1, h1]
                        hint = None
                        if hint0 is not None:
                            hb0 = hint0.get("bbox") if isinstance(hint0, dict) else hint0
                            hq0 = hint0.get("quad") if isinstance(hint0, dict) else None
                            if hb0:
                                hb2 = [hb0[0] + vel[0] * dt, hb0[1] + vel[1] * dt,
                                       hb0[2], hb0[3]]
                                if coord_scale != 1.0:
                                    hb2 = [float(v) / coord_scale for v in hb2]
                                hq2 = None
                                if hq0:
                                    hq2 = [[(float(p[0]) + vel[0] * dt) / coord_scale,
                                            (float(p[1]) + vel[1] * dt) / coord_scale]
                                           for p in hq0]
                                hint = {"bbox": hb2, "quad": hq2} if hq2 else hb2
                        bbox_frame = ([float(v) / coord_scale for v in bb]
                                      if coord_scale != 1.0 else list(bb))
                        crop, off, fd_ctx = None, (0, 0), None
                        fd_info = shared_fast["fd"]
                        if fd_info is not None:
                            # 同批多辆车共用一个帧 fd：首次拿初始引用，后续任务各自 retain
                            if not shared_fast["fd_owner_taken"]:
                                shared_fast["fd_owner_taken"] = True
                                own = fd_info
                            else:
                                own = self._retain_fast_fd(fd_info)
                            if own is not None:
                                try:
                                    crop, off = _crop_roi_fd(own, bbox_frame)
                                except Exception:
                                    crop, off = None, (0, 0)
                                if crop is not None:
                                    fd_ctx = {"fd": own["fd"], "w": own["w"],
                                              "h": own["h"], "hs": own["w"],
                                              "vs": own["h"], "_eng": own["eng"],
                                              "_slot": own["slot"]}
                                else:
                                    self._release_fast_fd(own)
                        if crop is None:
                            # RGA 路径不可用或失败：回退原 PyAV yuv420p 裁图
                            if not shared_fast["yuv_tried"]:
                                shared_fast["yuv_tried"] = True
                                try:
                                    vf2, snap_ts3 = self._fast_snapshot(90, min_ts=ts)
                                    if vf2 is not None:
                                        fmt_name = getattr(vf2.format, "name", "")
                                        if fmt_name != "yuv420p":
                                            vf2 = vf2.reformat(format="yuv420p")
                                        shared_fast["yuv"] = vf2
                                    if shared_fast["snap_ts"] is None:
                                        shared_fast["snap_ts"] = snap_ts3
                                except Exception:
                                    pass
                            yuv = shared_fast["yuv"]
                            if yuv is None:
                                return None
                            try:
                                crop, off = _crop_roi_yuv420p(yuv, bbox_frame)
                            except Exception:
                                crop, off = None, (0, 0)
                            if crop is None:
                                try:
                                    full_img = yuv.to_ndarray(format="bgr24")
                                    crop, off = extract_region(full_img, bbox_frame)
                                except Exception:
                                    return None
                            if crop is None:
                                return None
                        return crop, off, bb, hint, fd_ctx

                    def _prepare():
                        # 统计「取帧+车辆裁图」总耗时（OCR 线程内执行，服务日志可直接对比 RGA/旧 PyAV 两条路）
                        t0 = time.perf_counter()
                        try:
                            return _prepare_impl()
                        finally:
                            _timer_ocr.add("裁ROI", time.perf_counter() - t0)
                    return _prepare

                self._plate.submit(track, None, (0, 0), hint0, coord_scale=coord_scale,
                                   ref_bbox=ref_bbox, prepare=_make_fast_prepare())
                track.ocr_last = now
                count += 1
                if count >= batch:
                    break
            if count:
                _timer_ocr.add("排队总耗时", time.perf_counter() - t_all)
            return count
        if not use_4k_frame:
            if self._fast is not None:
                vf, snap_ts = self._fast_snapshot(40, min_ts=ts)
            else:
                with self._frame_lock:
                    vf = None
                    if self._detect_av is not None and self._detect_av[0] == ts:
                        vf = self._detect_av[1]
                    if vf is None:
                        vf = self._last_frame
        if vf is None and not use_4k_frame:
            return 0
        # 硬解帧（is_hw_owned）留在设备内存、没有可读的 planes：先下载转成 yuv420p，
        # 后续按 ROI 平面切片裁剪，避免每次 OCR 都整帧转 BGR。
        # 4K 主码流帧不在这里下载（reformat 约 50ms 会阻塞检测线程），推迟到 OCR 线程按需裁图
        if not use_4k_frame:
            try:
                fmt_name = vf.format.name
            except Exception:
                fmt_name = ""
            if fmt_name != "yuv420p":
                try:
                    vf = vf.reformat(format="yuv420p")
                except Exception as exc:
                    log.debug("原始帧转 yuv420p 失败: %s", exc)
        t_all = time.perf_counter()
        full = None
        use_roi = (not use_4k_frame) and \
            getattr(getattr(vf, "format", None), "name", "") == "yuv420p"
        shared4k = {"tried": False, "yuv": None}

        def _prepare_4k(bbox_frame):
            """在 OCR 线程里等 4K 主码流帧、下载成 yuv420p 并裁出车辆区域（同批次共用一次转换）。"""
            def _prepare():
                if not shared4k["tried"]:
                    shared4k["tried"] = True
                    frame4k, frame_ts = (req4k.wait(1.2) if req4k is not None
                                         else (None, None))
                    if frame4k is None:
                        self._ocr4k_misses += 1
                        log.debug("4K 帧等待超时（target=%.2f），跳过本次 OCR", float(ts))
                    else:
                        self._ocr4k_hits += 1
                        shared4k["yuv"] = frame4k
                        if not getattr(self, "_ocr4k_hit_logged", False):
                            self._ocr4k_hit_logged = True
                            log.info("OCR 使用 4K 主码流裁剪：frame_ts=%.2f det_ts=%.2f",
                                     frame_ts, float(ts))
                yuv = shared4k["yuv"]
                if yuv is None:
                    return None, (0, 0)
                t_crop = time.perf_counter()
                try:
                    crop, off = _crop_roi_yuv420p(yuv, bbox_frame)
                except Exception:
                    crop, off = None, (0, 0)
                if crop is None:
                    try:
                        full_img = yuv.to_ndarray(format="bgr24")
                        crop, off = extract_region(full_img, bbox_frame)
                    except Exception:
                        return None, (0, 0)
                _timer_ocr.add("裁ROI", time.perf_counter() - t_crop)
                return crop, off
            return _prepare
        # 帧可能来自低分辨率检测流（如 1080p）：整车框在显示坐标（如 4K）里，
        # 裁图前要按帧/显示比例换算，OCR 结果坐标再按该比例换算回显示坐标
        coord_scale = 1.0
        try:
            if vf.width and self._src_w and int(vf.width) != int(self._src_w):
                coord_scale = float(self._src_w) / float(vf.width)
        except Exception:
            coord_scale = 1.0
        count = 0
        for track in pending:
            t0 = time.perf_counter()
            crop, offset = None, (0, 0)
            ref_bbox = list(track.bbox)
            bbox = ref_bbox
            # 车身框尺寸变化较大时不再复用旧车牌框（视角变了，旧相对位置已漂移），
            # 传 hint=None 让 OCR 在当前帧重新定位一次车牌
            stale = plate_stale(track)
            hint = None if stale else plate_hint(track)
            # 原生管线抓到的是最新快照帧，可能比被检测帧新几十~百毫秒：
            # 把车辆框/车牌框按速度外推到快照时刻再裁图与计算相对位置，
            # 否则用落后几帧的框去裁新画面，车牌容易被裁偏/定位不准
            if snap_ts is not None and snap_ts > track.detect_ts + 0.005:
                try:
                    bb_at, pb_at, pq_at = track.at(snap_ts, max_extrap=EXTRAP_MAX_SEC)
                except Exception:
                    bb_at = pb_at = pq_at = None
                if bb_at and bb_at[2] > 0:
                    ref_bbox = list(bb_at)
                    bbox = ref_bbox
                    if not stale and pb_at:
                        hint = {"bbox": pb_at, "quad": pq_at} if pq_at else pb_at
                    elif stale:
                        hint = None
            if coord_scale != 1.0:
                x, y, w, h = bbox
                bbox = [x / coord_scale, y / coord_scale, w / coord_scale, h / coord_scale]
            if use_4k_frame:
                self._plate.submit(track, None, (0, 0), hint, coord_scale=coord_scale,
                                   ref_bbox=ref_bbox, prepare=_prepare_4k(bbox))
                _timer_ocr.add("裁ROI", time.perf_counter() - t0)
                track.ocr_last = now
                count += 1
                if count >= batch:
                    break
                continue
            if use_roi:
                try:
                    crop, offset = _crop_roi_yuv420p(vf, bbox)
                except Exception as exc:
                    log.debug("ROI 裁剪失败，回退整帧转换: %s", exc)
                    use_roi = False
                if crop is None and use_roi:
                    continue
            if crop is None:
                if full is None:
                    t1 = time.perf_counter()
                    try:
                        full = vf.to_ndarray(format="bgr24")
                    except Exception as exc:
                        log.debug("取原图失败: %s", exc)
                        return count
                    _timer_ocr.add("整帧转BGR", time.perf_counter() - t1)
                crop, offset = extract_region(full, bbox)
                if crop is None:
                    continue
            _timer_ocr.add("裁ROI", time.perf_counter() - t0)
            track.ocr_last = now
            if stale:
                log.debug("车牌位置重定位 #%d w=%.0f ref=%.0f", track.id,
                          track.bbox[2], getattr(track, "plate_ref_w", 0.0))
            self._plate.submit(track, crop, offset, hint, coord_scale=coord_scale,
                               ref_bbox=ref_bbox)
            count += 1
            if count >= batch:
                break
        if count:
            _timer_ocr.add("排队总耗时", time.perf_counter() - t_all)
        return count
