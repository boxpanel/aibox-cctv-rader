# -*- coding: utf-8 -*-
"""检测后端统一协议（Python 侧 IDetectorBackend）。

上层业务（推流、跟踪、告警、OCR）只依赖本模块的 DetectResult / DetectBox 与
IDetectorBackend.push_frame() / get_latest_boxes()，不关心底层是 RK NPU、
桌面 GPU 还是 CPU：

    RockchipFastDetBackend  → app/native/rk_fast_det.so（MPP+RGA+多核RKNN+C++后处理）
    DesktopGpuBackend       → 现有 Detector（PyTorch CUDA / ONNXRuntime CUDA/DML/OpenVINO）
    DesktopCppGpuBackend    → 预留：NVDEC + CUDA/NPP + TensorRT C++ 零拷贝后端

路由由 app/hardware.py 根据芯片、内存与显存给出。
"""
from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class DetectBox:
    cls_id: int          # 类别 id（Rockchip 后端为 COCO 索引；桌面后端的名字见 name）
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    name: str = ""


@dataclass
class DetectResult:
    pts_ms: int = 0
    src_w: int = 0
    src_h: int = 0
    boxes: list[DetectBox] = field(default_factory=list)
    backend: str = ""
    profile: str = ""
    # 零拷贝结果视图（原生后端）：flat[i] = [x1,y1,x2,y2,score,cls,0,0]，前 flat_count 行有效；
    # boxes 为空时由消费方直接读 flat，避免逐框构造 DetectBox / tuple
    flat: Any = None
    flat_count: int = 0


class IDetectorBackend(ABC):
    """所有检测后端统一接口：push_frame() + get_latest_boxes()。"""

    name: str = ""
    profile: str = ""

    @abstractmethod
    def push_frame(self, frame: Any, pts_ms: int = 0, key: bool = False) -> int:
        """送入一帧（Rockchip 后端为压缩码流，桌面后端为图像帧）。"""

    @abstractmethod
    def get_latest_boxes(self, timeout_ms: int = 0) -> DetectResult | None:
        """取最新检测结果；无结果返回 None。"""

    @abstractmethod
    def stats(self) -> dict:
        """运行统计（耗时/帧数/后端信息）。"""

    def request_snapshot(self) -> None:
        return None

    def get_snapshot(self):
        return None

    @abstractmethod
    def close(self) -> None:
        ...


class RockchipFastDetBackend(IDetectorBackend):
    """Rockchip NPU 零拷贝后端（pybind11 扩展 rk_fast_det.so）。"""

    def __init__(self, model_path, src_w: int, src_h: int, conf: float,
                 crop: tuple[int, int, int, int] | None = None,
                 npu_cores: int = 1, profile: str = "npu_single_balanced",
                 names: dict[int, str] | None = None, codec: str = "h264"):
        from .fastdet import FastDet
        from .edge_infer import DEFAULT_COCO_NAMES
        self.name = "rockchip_npu"
        self.profile = profile
        self.codec = codec
        self._names = dict(names or DEFAULT_COCO_NAMES)
        self._engine = FastDet(model_path, src_w, src_h, conf, crop,
                               npu_cores=npu_cores, profile=profile, codec=codec)
        self.src_w = int(src_w)
        self.src_h = int(src_h)
        # 配置 C++ 结果整理表（类别名/保留集合/阈值/中文名/车辆限高/弱检出上限）
        try:
            from .detector import (CN_NAMES, KEEP_CLASSES, MAX_ASPECT, MAX_H_FRAC,
                                   MIN_CONF, VEHICLE_CLASSES, WEAK_LIMIT)
            self._fmt_ready = bool(self._engine.configure_format(
                self._names, CN_NAMES, KEEP_CLASSES, MIN_CONF, MAX_ASPECT,
                VEHICLE_CLASSES, MAX_H_FRAC, WEAK_LIMIT))
        except Exception:
            log.debug("C++ 检测结果整理初始化失败，回退 format_edge_preds", exc_info=True)
            self._fmt_ready = False

    def push_frame(self, frame: Any, pts_ms: int = 0, key: bool = False) -> int:
        """Rockchip 后端在 C++ 内完成硬解，frame 为访问单元字节串（H.264 Annex-B / VP9 裸帧）。"""
        if isinstance(frame, (bytes, bytearray, memoryview)):
            return int(self._engine.feed(bytes(frame), int(pts_ms), bool(key)))
        raise TypeError("RockchipFastDetBackend.push_frame 需要压缩码流 bytes")

    def get_latest_boxes(self, timeout_ms: int = 0) -> DetectResult | None:
        flat = getattr(self._engine, "flat_boxes", None)
        if flat is not None:
            wr = self._engine.wait_flat(int(timeout_ms))
            if wr is None:
                return None
            pts_ms, count = wr
            return DetectResult(pts_ms=int(pts_ms), src_w=self.src_w, src_h=self.src_h,
                                backend=self.name, profile=self.profile,
                                flat=flat, flat_count=int(count))
        res = self._engine.wait(int(timeout_ms))
        if res is None:
            return None
        # 结果队列可能积压（Python 检测循环比推理慢时）：丢掉队列里的旧帧，
        # 只处理最新一帧。逐帧消费旧结果会让检测内容时间越来越落后画面，
        # 外推上限也追不回来，表现为框整体偏移/滞后。
        while True:
            nxt = self._engine.wait(0)
            if nxt is None:
                break
            res = nxt
        pts_ms, boxes = res
        out = []
        for cid, score, x1, y1, x2, y2 in boxes:
            cid = int(cid)
            out.append(DetectBox(
                cls_id=cid, score=float(score), x1=float(x1), y1=float(y1),
                x2=float(x2), y2=float(y2), name=self._names.get(cid, str(cid)),
            ))
        return DetectResult(pts_ms=int(pts_ms), src_w=self.src_w, src_h=self.src_h,
                            boxes=out, backend=self.name, profile=self.profile)

    def format_flat(self, w: int, h: int, conf: float):
        if not getattr(self, "_fmt_ready", False):
            return None
        return self._engine.format_flat(w, h, conf)

    def sample_stats(self):
        return self._engine.sample_stats()

    def stats(self) -> dict:
        d = dict(self._engine.stats())
        d.setdefault("backend", self.name)
        d.setdefault("profile", self.profile)
        return d

    def request_snapshot(self) -> None:
        self._engine.request_snapshot()

    def get_snapshot(self):
        return self._engine.get_snapshot()

    def get_snapshot_near(self, want_pts_ms: int, max_dist_ms: int = 120):
        fn = getattr(self._engine, "get_snapshot_near", None)
        if fn is None:
            return None
        return fn(int(want_pts_ms), int(max_dist_ms))

    def last_ready_ms(self) -> float:
        """最近一次取帧结果的后处理完成时刻（CLOCK_MONOTONIC ms，无则 0）。"""
        fn = getattr(self._engine, "last_ready_ms", None)
        try:
            return float(fn()) if callable(fn) else float(fn or 0.0)
        except Exception:
            return 0.0

    def grab_snapshot_fd(self, want_pts_ms: int, max_dist_ms: int = 120):
        """零拷贝抓帧：返回 (slot, fd, w, h, pts_ms) 或 None（NV12 dma-buf）。"""
        fn = getattr(self._engine, "grab_snapshot_fd", None)
        if fn is None:
            return None
        return fn(int(want_pts_ms), int(max_dist_ms))

    def retain_snapshot_fd(self, slot: int) -> bool:
        fn = getattr(self._engine, "retain_snapshot_fd", None)
        return bool(fn(int(slot))) if fn is not None else False

    def release_snapshot_fd(self, slot: int) -> bool:
        fn = getattr(self._engine, "release_snapshot_fd", None)
        return bool(fn(int(slot))) if fn is not None else False

    def close(self) -> None:
        try:
            self._engine.close()
        except Exception:
            pass


class DesktopGpuBackend(IDetectorBackend):
    """桌面 GPU / CPU 兜底后端：包装现有 Detector（PyTorch CUDA / ONNXRuntime）。

    与 RockchipFastDetBackend 暴露完全一致的 push_frame()/get_latest_boxes()；
    后续可替换为 C++ NVDEC + CUDA/NPP + TensorRT 零拷贝实现而不改上层。
    """

    def __init__(self, detector, profile: str = "gpu_standard", conf: float | None = None,
                 backend_name: str = "", device_kind: str = ""):
        self._detector = detector
        self.name = backend_name or (
            "desktop_gpu" if str(getattr(detector, "device", "")).startswith(("cuda", "gpu"))
            else "cpu")
        self.device_kind = device_kind
        self.profile = profile
        self._conf = conf
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self._seq = 0
        self._latest: DetectResult | None = None

    def push_frame(self, frame: Any, pts_ms: int = 0, key: bool = False) -> int:
        h, w = frame.shape[:2]
        conf = 0.42 if self._conf is None else float(self._conf)
        dets = self._detector.detect(frame, conf=conf)
        boxes = []
        for d in dets or []:
            x, y, bw, bh = d.get("bbox") or (0, 0, 0, 0)
            boxes.append(DetectBox(
                cls_id=int(d.get("cls_id", -1)), score=float(d.get("conf") or 0.0),
                x1=float(x), y1=float(y), x2=float(x + bw), y2=float(y + bh),
                name=str(d.get("cls") or ""),
            ))
        res = DetectResult(pts_ms=int(pts_ms) or int(time.time() * 1000),
                           src_w=int(w), src_h=int(h), boxes=boxes,
                           backend=self.name, profile=self.profile)
        with self._cv:
            self._latest = res
            self._seq += 1
            self._cv.notify_all()
        return len(boxes)

    def get_latest_boxes(self, timeout_ms: int = 0) -> DetectResult | None:
        deadline = time.time() + max(0, int(timeout_ms)) / 1000.0
        with self._cv:
            if self._latest is None and timeout_ms > 0:
                self._cv.wait(timeout=max(0.0, deadline - time.time()))
            res, self._latest = self._latest, None
            return res

    def stats(self) -> dict:
        det = self._detector
        return {
            "backend": self.name,
            "profile": self.profile,
            "device_kind": self.device_kind,
            "device": str(getattr(det, "device_label", "") or getattr(det, "device", "")),
            "last_infer_ms": float(getattr(det, "last_infer_ms", 0.0) or 0.0),
            "last_pred_count": int(getattr(det, "last_pred_count", 0) or 0),
            "last_keep_count": int(getattr(det, "last_keep_count", 0) or 0),
        }

    def close(self) -> None:
        return None


def create_backend(route: dict | None, detector=None, model_path: str | None = None,
                   src_w: int = 0, src_h: int = 0, conf: float = 0.42,
                   crop=None, names: dict | None = None) -> IDetectorBackend:
    """按 hardware.route() 的路由结果创建统一后端实例。"""
    route = route or {}
    name = str(route.get("profile") or "cpu")
    backend = str(route.get("backend") or "cpu")
    if backend == "rockchip_npu" and detector is not None and src_w > 0 and src_h > 0:
        model = model_path or str(getattr(detector, "model_path", "") or "")
        cores = route.get("npu_cores")
        npu_cores = int(cores) if isinstance(cores, (int, float)) and cores else 1
        return RockchipFastDetBackend(model, src_w, src_h, conf, crop=crop,
                                      npu_cores=npu_cores, profile=name, names=names)
    if detector is not None:
        return DesktopGpuBackend(
            detector, profile=name, conf=conf, backend_name=backend or "cpu",
            device_kind=str(route.get("device_kind") or ""),
        )
    raise RuntimeError(f"无法为 profile={name} backend={backend} 创建检测后端")
