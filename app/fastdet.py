# -*- coding: utf-8 -*-
"""RK3568/RK3576/RK3588 原生零拷贝检测后端封装。

优先加载 pybind11 扩展 app/native/rk_fast_det.so（DetectorBackend）；缺失时回退
ctypes 兼容层 app/native/libfastdet.so。两条入口都指向同一套 C++ 引擎：
MPP 硬解（dma-buf fd）→ RGA 缩放/裁剪写入 rknn_create_mem 物理内存 → 多核 RKNN
ping-pong 异步推理 → C++ 阈值过滤/反量化/NMS 后处理。

环境变量：
    CCTV_FASTDET=0|off        禁用原生管线
    CCTV_FASTDET=1|on         强制启用（初始化失败仍回退）
    CCTV_FASTDET=auto（默认） 满足条件时启用
    CCTV_FASTDET_SO           自定义 ctypes .so 路径
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from pathlib import Path

log = logging.getLogger(__name__)
os.environ.setdefault("RKNN_LOG_LEVEL", "1")

MAX_BOXES = 64
_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_SO_PATH = _NATIVE_DIR / "libfastdet.so"


class _Box(ctypes.Structure):
    _fields_ = [
        ("cls", ctypes.c_int32),
        ("score", ctypes.c_float),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
    ]


class _Cfg(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("src_w", ctypes.c_int32),
        ("src_h", ctypes.c_int32),
        ("conf", ctypes.c_float),
        ("crop_x", ctypes.c_int32),
        ("crop_y", ctypes.c_int32),
        ("crop_w", ctypes.c_int32),
        ("crop_h", ctypes.c_int32),
        ("npu_cores", ctypes.c_int32),
        ("profile", ctypes.c_char_p),
        ("codec", ctypes.c_int32),
    ]


class _Stats(ctypes.Structure):
    _fields_ = [
        ("frames", ctypes.c_uint64),
        ("inferred", ctypes.c_uint64),
        ("dropped", ctypes.c_uint64),
        ("bad_frames", ctypes.c_uint64),
        ("info_change", ctypes.c_uint64),
        ("no_frame", ctypes.c_uint64),
        ("no_free", ctypes.c_uint64),
        ("rga_fail", ctypes.c_uint64),
        ("feed_err", ctypes.c_uint64),
        ("rga_ms", ctypes.c_double),
        ("run_ms", ctypes.c_double),
        ("get_ms", ctypes.c_double),
        ("post_ms", ctypes.c_double),
        ("setio_ms", ctypes.c_double),
        ("wait_free_ms", ctypes.c_double),
        ("last_count", ctypes.c_int32),
        ("in_w", ctypes.c_int32),
        ("in_h", ctypes.c_int32),
        ("out_type", ctypes.c_int32),
        ("out_c", ctypes.c_int32),
        ("out_n", ctypes.c_int32),
        ("state", ctypes.c_int32),
        ("npu_cores", ctypes.c_int32),
        ("busy_banks", ctypes.c_int32),
        ("dec_ms", ctypes.c_double),
        ("dec_n", ctypes.c_uint64),
    ]


def so_path() -> Path:
    env = (os.environ.get("CCTV_FASTDET_SO") or "").strip()
    return Path(env) if env else _SO_PATH


def enabled_by_env() -> bool:
    val = (os.environ.get("CCTV_FASTDET") or "auto").strip().lower()
    if val in ("0", "off", "false", "no", "disable", "disabled"):
        return False
    return True


def available() -> bool:
    if not enabled_by_env():
        return False
    if not (_NATIVE_DIR / "rk_fast_det.so").is_file() and not so_path().is_file():
        return False
    try:
        if not Path("/dev/rga").exists() or not Path("/dev/mpp_service").exists():
            return False
    except Exception:
        pass
    return True


_LIB = None
_LIB_LOCK = threading.Lock()
_PYBIND = None
_PYBIND_TRIED = False


def _load_pybind():
    global _PYBIND, _PYBIND_TRIED
    if _PYBIND_TRIED:
        return _PYBIND
    _PYBIND_TRIED = True
    try:
        p = str(_NATIVE_DIR)
        if p not in sys.path:
            sys.path.insert(0, p)
        import rk_fast_det  # type: ignore
        _PYBIND = rk_fast_det
    except Exception as exc:
        log.debug("rk_fast_det pybind11 扩展不可用，回退 ctypes: %s", exc)
        _PYBIND = None
    return _PYBIND


def _load_lib():
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        lib = ctypes.CDLL(str(so_path()))
        lib.fastdet_create.argtypes = [ctypes.POINTER(_Cfg), ctypes.c_char_p, ctypes.c_int]
        lib.fastdet_create.restype = ctypes.c_void_p
        lib.fastdet_destroy.argtypes = [ctypes.c_void_p]
        lib.fastdet_destroy.restype = None
        lib.fastdet_feed.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
                                     ctypes.c_int64, ctypes.c_int]
        lib.fastdet_feed.restype = ctypes.c_int
        lib.fastdet_wait.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Box),
                                     ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                     ctypes.POINTER(ctypes.c_int64)]
        lib.fastdet_wait.restype = ctypes.c_int
        lib.fastdet_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Stats)]
        lib.fastdet_stats.restype = ctypes.c_int
        lib.fastdet_request_snapshot.argtypes = [ctypes.c_void_p]
        lib.fastdet_request_snapshot.restype = ctypes.c_int
        lib.fastdet_get_snapshot.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.fastdet_get_snapshot.restype = ctypes.c_int
        if hasattr(lib, "fastdet_get_snapshot_near"):
            lib.fastdet_get_snapshot_near.argtypes = [
                ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.fastdet_get_snapshot_near.restype = ctypes.c_int
        _LIB = lib
        return lib


class FastDet:
    """原生检测引擎（pybind11 优先，ctypes 兼容层兜底）。"""

    def __init__(self, model_path, src_w: int, src_h: int, conf: float,
                 crop: tuple[int, int, int, int] | None = None,
                 npu_cores: int = 1, profile: str = "", codec: str = "h264"):
        self.src_w = int(src_w)
        self.src_h = int(src_h)
        self.model_path = str(model_path)
        self.crop = tuple(int(v) for v in crop) if crop else (0, 0, 0, 0)
        self.npu_cores = max(1, int(npu_cores or 1))
        self.profile = str(profile or "")
        self.codec_id = {"h264": 0, "hevc": 1, "vp9": 2}.get(str(codec or "").lower(), 0)
        self._py = None
        self._handle = None
        self._lib = None
        # 零拷贝结果视图：C++ 平铺缓冲（64×8 float）只映射一次，每帧只取 count
        self._flat = None
        mod = _load_pybind()
        if mod is not None:
            self._py = mod.DetectorBackend(
                self.model_path, self.src_w, self.src_h, float(conf),
                self.crop[0], self.crop[1], self.crop[2], self.crop[3],
                self.npu_cores, self.profile, self.codec_id,
            )
            try:
                if hasattr(self._py, "flat_ptr"):
                    import numpy as np
                    buf = (ctypes.c_float * (MAX_BOXES * 8)).from_address(
                        int(self._py.flat_ptr))
                    self._flat = np.frombuffer(buf, dtype=np.float32).reshape(MAX_BOXES, 8)
            except Exception as exc:
                log.debug("零拷贝结果视图不可用，回退逐框转换: %s", exc)
                self._flat = None
            st = self.stats()
            log.info("原生零拷贝检测管线就绪(pybind11): model=%s src=%dx%d in=%dx%d "
                     "out=[%d,%d] type=%d cores=%d profile=%s",
                     Path(model_path).name, self.src_w, self.src_h, st["in_w"], st["in_h"],
                     st["out_c"], st["out_n"], st["out_type"], st.get("npu_cores", self.npu_cores),
                     self.profile or "-")
            return
        lib = _load_lib()
        self._lib = lib
        cfg = _Cfg(
            model_path=self.model_path.encode("utf-8"),
            src_w=self.src_w, src_h=self.src_h, conf=float(conf),
            crop_x=self.crop[0], crop_y=self.crop[1],
            crop_w=self.crop[2], crop_h=self.crop[3],
            npu_cores=self.npu_cores, profile=self.profile.encode("utf-8"),
            codec=self.codec_id,
        )
        err = ctypes.create_string_buffer(512)
        h = lib.fastdet_create(ctypes.byref(cfg), err, len(err))
        if not h:
            raise RuntimeError(f"fastdet 初始化失败: {err.value.decode('utf-8', 'replace')}")
        self._handle = h
        st = self.stats()
        log.info("原生零拷贝检测管线就绪(ctypes): model=%s src=%dx%d in=%dx%d out=[%d,%d] "
                 "type=%d cores=%d profile=%s", Path(model_path).name, self.src_w, self.src_h,
                 st["in_w"], st["in_h"], st["out_c"], st["out_n"], st["out_type"],
                 st.get("npu_cores", self.npu_cores), self.profile or "-")

    def feed(self, data: bytes, pts_ms: int, key: bool = False) -> int:
        if self._py is not None:
            return int(self._py.push_frame(data, int(pts_ms), bool(key)))
        h = self._handle
        if not h or not data:
            return -1
        return int(self._lib.fastdet_feed(h, data, len(data), int(pts_ms), 1 if key else 0))

    @property
    def flat_boxes(self):
        """预分配的平铺结果视图 [64, 8]（[x1,y1,x2,y2,score,cls,0,0]），无扩展时为 None。"""
        return self._flat

    def configure_format(self, names, cn_names, keep_classes, min_conf, max_aspect,
                         vehicle_classes, max_h_frac, weak_limit) -> bool:
        """配置 C++ 检测结果整理表（类别/阈值/中文名/限高/弱检出上限），只调用一次。"""
        py = self._py
        if py is None or not hasattr(py, "configure_format"):
            return False
        py.configure_format(names, cn_names, keep_classes, min_conf, max_aspect,
                            vehicle_classes, float(max_h_frac), int(weak_limit))
        return True

    def format_flat(self, w: int, h: int, conf: float):
        """用 C++ 把最近一次 wait_flat 的共享缓冲整理成 [detections, weak]。

        等价于 detector.format_edge_preds(flat→preds, w, h, conf)，但省掉 Python
        逐框 tuple/dict/去重/限高循环；未配置或旧扩展返回 None 由调用方回退。
        """
        py = self._py
        if py is None or not hasattr(py, "format_flat"):
            return None
        return py.format_flat(int(w), int(h), float(conf))

    def sample_stats(self):
        """轻量逐帧统计（11 元组），等价于 stats() 中采样/耗时所需字段；旧扩展返回 None。"""
        py = self._py
        if py is None or not hasattr(py, "sample_stats"):
            return None
        return py.sample_stats()

    def wait_flat(self, timeout_ms: int = 50):
        """阻塞等一帧结果并写入共享缓冲，返回 (pts_ms, count) 或 None。

        C++ 侧在条件变量上等待前已释放 GIL，Python 不被轮询/字节码调度拖累；
        每帧只回传两个整数，检测框通过预映射的 numpy 视图原地读取。
        """
        py = self._py
        if py is None or self._flat is None:
            return None
        n = int(py.wait_flat(int(timeout_ms)))
        if n < 0:
            return None
        return int(py.last_pts_ms), n

    def wait(self, timeout_ms: int = 50):
        """等待一帧结果；返回 (pts_ms, [(cls, score, x1, y1, x2, y2), ...]) 或 None。"""
        if self._py is not None:
            res = self._py.get_latest_boxes(int(timeout_ms))
            if res is None:
                return None
            pts, items, _count = res
            return int(pts), [(int(c), float(s), float(a), float(b), float(cc), float(d))
                              for c, s, a, b, cc, d in items]
        h = self._handle
        if not h:
            return None
        arr = (_Box * MAX_BOXES)()
        cnt = ctypes.c_int(0)
        pts = ctypes.c_int64(0)
        rc = self._lib.fastdet_wait(h, int(timeout_ms), arr, MAX_BOXES,
                                    ctypes.byref(cnt), ctypes.byref(pts))
        if rc <= 0:
            return None
        n = max(0, min(cnt.value, MAX_BOXES))
        boxes = [(int(arr[i].cls), float(arr[i].score), float(arr[i].x1), float(arr[i].y1),
                  float(arr[i].x2), float(arr[i].y2)) for i in range(n)]
        return int(pts.value), boxes

    def request_snapshot(self):
        if self._py is not None:
            self._py.request_snapshot()
        elif self._handle:
            self._lib.fastdet_request_snapshot(self._handle)

    def get_snapshot(self):
        if self._py is not None:
            res = self._py.get_snapshot()
            if res is None:
                return None
            return bytes(res[0]), int(res[1])
        h = self._handle
        if not h:
            return None
        need = self.src_w * self.src_h * 3 // 2
        buf = (ctypes.c_uint8 * need)()
        w = ctypes.c_int(0)
        hh = ctypes.c_int(0)
        pts = ctypes.c_int64(0)
        rc = self._lib.fastdet_get_snapshot(h, buf, need, ctypes.byref(w),
                                            ctypes.byref(hh), ctypes.byref(pts))
        if rc != 1:
            return None
        return bytes(buf), int(pts.value)

    def get_snapshot_near(self, want_pts_ms: int, max_dist_ms: int = 120):
        """从解码帧内存环形缓存取最接近 want_pts_ms 的一帧（want_pts_ms<0 取最新）。"""
        if self._py is not None:
            fn = getattr(self._py, "get_snapshot_near", None)
            if fn is None:
                return None
            res = fn(int(want_pts_ms), int(max_dist_ms))
            if res is None:
                return None
            return bytes(res[0]), int(res[1])
        h = self._handle
        if not h or not hasattr(self._lib, "fastdet_get_snapshot_near"):
            return None
        need = self.src_w * self.src_h * 3 // 2
        buf = (ctypes.c_uint8 * need)()
        w = ctypes.c_int(0)
        hh = ctypes.c_int(0)
        pts = ctypes.c_int64(0)
        rc = self._lib.fastdet_get_snapshot_near(
            h, int(want_pts_ms), int(max_dist_ms), buf, need,
            ctypes.byref(w), ctypes.byref(hh), ctypes.byref(pts))
        if rc != 1:
            return None
        return bytes(buf), int(pts.value)

    def last_ready_ms(self) -> float:
        """最近一次取帧结果的后处理完成时刻（CLOCK_MONOTONIC ms，无则 0）。"""
        py = self._py
        if py is None:
            return 0.0
        try:
            return float(getattr(py, "last_ready_ms", 0.0) or 0.0)
        except Exception:
            return 0.0

    def grab_snapshot_fd(self, want_pts_ms: int, max_dist_ms: int = 120):
        """零拷贝抓帧：返回 (slot, fd, w, h, pts_ms) 或 None（仅 pybind11 扩展支持）。

        fd 为环形缓存槽位的 NV12 dma-buf，供 RGA 直接裁剪；用完必须调用
        release_snapshot_fd(slot)，或用 retain_snapshot_fd 追加同帧引用。
        """
        py = self._py
        fn = getattr(py, "grab_snapshot_fd", None) if py is not None else None
        if fn is None:
            return None
        res = fn(int(want_pts_ms), int(max_dist_ms))
        if res is None:
            return None
        slot, fd, w, h, pts = res
        return int(slot), int(fd), int(w), int(h), int(pts)

    def retain_snapshot_fd(self, slot: int) -> bool:
        py = self._py
        fn = getattr(py, "retain_snapshot_fd", None) if py is not None else None
        if fn is None:
            return False
        return bool(fn(int(slot)))

    def release_snapshot_fd(self, slot: int) -> bool:
        py = self._py
        fn = getattr(py, "release_snapshot_fd", None) if py is not None else None
        if fn is None:
            return False
        return bool(fn(int(slot)))

    def stats(self) -> dict:
        # 耗时字段是引擎「累计平均」，调用方会按累计计数差分还原每帧样本，
        # 这里不能提前四舍五入（乘上累计帧数后误差会被放大），保留原始精度
        if self._py is not None:
            return dict(self._py.stats())
        h = self._handle
        if not h:
            return {}
        st = _Stats()
        self._lib.fastdet_stats(h, ctypes.byref(st))
        return {
            "frames": int(st.frames), "inferred": int(st.inferred), "dropped": int(st.dropped),
            "bad_frames": int(st.bad_frames), "info_change": int(st.info_change),
            "no_frame": int(st.no_frame), "no_free": int(st.no_free),
            "rga_fail": int(st.rga_fail), "feed_err": int(st.feed_err),
            "busy_banks": int(st.busy_banks),
            "rga_ms": float(st.rga_ms), "run_ms": float(st.run_ms),
            "get_ms": float(st.get_ms), "post_ms": float(st.post_ms),
            "setio_ms": float(st.setio_ms),
            "wait_free_ms": float(st.wait_free_ms),
            "last_count": int(st.last_count),
            "in_w": int(st.in_w), "in_h": int(st.in_h), "out_type": int(st.out_type),
            "out_c": int(st.out_c), "out_n": int(st.out_n),
            "npu_cores": int(st.npu_cores),
            "dec_ms": float(st.dec_ms),
            "dec_n": int(st.dec_n),
        }

    def close(self):
        if self._py is not None:
            try:
                self._py.close()
            except Exception:
                pass
            self._py = None
            return
        h, self._handle = self._handle, None
        if h:
            try:
                self._lib.fastdet_destroy(h)
            except Exception:
                pass
