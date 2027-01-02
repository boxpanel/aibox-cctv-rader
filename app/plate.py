# -*- coding: utf-8 -*-
"""专用车牌识别：YOLO 车牌检测（带 4 角点）+ CRNN 字符识别（GPU）。

检测器定位单层/双层车牌，模型同时输出车牌 4 个角点，先做透视校正把斜视
车牌拉正，双层牌再按上下两行拼接后送入 CRNN，输出车牌号、字符置信度与
车牌颜色，同时生成车牌小图供前端卡片展示。

模型权重放在 models/ 目录：
- yolo26n-plate-detect.pt  YOLO26n-pose 车牌检测（2 类：单层/双层 + 4 角点）
- yolo26s-plate-detect.pt  旧版 YOLO26s-pose 权重（缺失 n 版时兜底）
- plate_detect.pt          旧版 YOLOv8s 车牌检测（只有矩形框，缺角点时兜底）
- plate_rec_color.pth      CRNN 字符 + 颜色识别
来源 https://github.com/we0091234/yolo26-plate（上游未附独立 License，
父仓库为 GPL-3.0 系列；内部使用无碍，对外分发前请先确认授权）。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import plate_rules as _pr
from .timing import SegmentTimer

log = logging.getLogger(__name__)
_timer = SegmentTimer("车牌")

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
POSE_WEIGHTS = MODEL_DIR / "yolo26n-plate-detect.pt"
LEGACY_POSE_WEIGHTS = MODEL_DIR / "yolo26s-plate-detect.pt"
DETECT_WEIGHTS = MODEL_DIR / "plate_detect.pt"
REC_WEIGHTS = MODEL_DIR / "plate_rec_color.pth"
# 边缘模型：实际目标平台由云端产物/平台 pin 决定，本地文件名固定为当前生产平台 rk3576
RKNN_DIR = MODEL_DIR / "rknn"
POSE_RKNN = RKNN_DIR / "plate_pose_640_rk3576.rknn"
POSE_ONNX = RKNN_DIR / "plate_pose_640.onnx"
POSE_META = RKNN_DIR / "plate_pose_640.meta.json"
REC_RKNN = RKNN_DIR / "plate_rec_rk3576.rknn"
REC_ONNX = RKNN_DIR / "plate_rec.onnx"
REC_META = RKNN_DIR / "plate_rec.meta.json"
REC_INPUT_W, REC_INPUT_H = 168, 48

DETECT_SIZE = 1280  # 实测整车单轮 1280（FP16）召回 96%、约 13ms，综合最优
DETECT_CONF = 0.18  # 脏污/灰雾车牌检测置信度会偏低，放宽检出，靠格式校验兜住误检
MIN_PLATE_W = 18  # 车牌定位的最小宽度（仅定位，不识别）；远车车牌只有十几像素
MIN_PLATE_H = 8
MIN_REC_W = 32  # 低于这个宽度不强行识别，只报告位置
MIN_REC_H = 12
ACCEPT_CONF = 0.55  # 最小字符置信度达到该值才认为结果足够可靠、无需继续重试
# 整车没检出时，按车身高度切成几条带分别放大扫描（每条带单独推理相当于放大车牌）。
SCAN_BANDS = ((0.30, 0.75), (0.55, 1.0))

# 难例采集：低于正式检测阈值但高于该比例的候选框作为弱检出上报（仅带角点的新版权重）
WEAK_CONF_RATIO = 0.5
WEAK_LIMIT = 20

# 车牌字符集与格式规则按国家独立（app/plate_rules.py）：实际识别字符集由当前
# 车牌识别模型 meta（charset/chars）决定，取不到时回退 PLATE_COUNTRY。
# PLATE_CHARS/PROVINCES/SUFFIX 保留为 CN 默认常量以兼容旧引用，内部编解码统一用
# _pr.active_charset() / _pr.rule_country()。
PLATE_CHARS = _pr.PLATE_CHARSETS["CN"]
PROVINCES = _pr.CN_PROVINCES
SUFFIX = _pr.CN_SUFFIX
COLORS = ["黑色", "蓝色", "绿色", "白色", "黄色"]
MEAN, STD = 0.588, 0.193

# Real-ESRGAN 超分在 CPU 上单次要几百毫秒，会明显拖慢实时检测；
# 实测对车牌字符的收益也很小，默认关闭，仅在离线排查时打开。
USE_SR = False

# 可重入锁：_get() 持有锁补载边缘模型时会调用 _reload_edge_*（内部需要再次加锁）
_lock = threading.RLock()
_detector = None
_recognizer = None
_device = None
_failed = False
_tls = threading.local()
# 边缘后端（RKNN / ONNXRuntime）状态：非空时不加载也不依赖 PyTorch
_edge_det = None
_edge_rec = None
_edge_det_kind = ""
_edge_rec_kind = ""
_edge_det_size = 640
_edge_det_names = {0: "single", 1: "double"}
# 最近一次加载的边缘模型文件 sha256（热更新时若文件未变则跳过重复加载）
_edge_det_sha = ""
_edge_rec_sha = ""
# 最近一次边缘车牌模型加载/热更新的失败原因（供云端同步把真实原因回显到页面）
_edge_last_error = ""


def last_edge_error() -> str:
    """最近一次车牌边缘模型加载失败的原因（成功加载后清空）。"""
    return _edge_last_error


# ---------- 原生零拷贝车牌推理（RKNN C API + RGA，pybind11 rk_fast_det） ----------
_NATIVE_TRIED = False
_NATIVE_MOD = None


def _native_enabled() -> bool:
    return str(os.environ.get("CCTV_PLATE_NATIVE", "1")).strip().lower() not in (
        "0", "off", "false", "no")


def _native_module():
    global _NATIVE_TRIED, _NATIVE_MOD
    if _NATIVE_TRIED:
        return _NATIVE_MOD
    _NATIVE_TRIED = True
    if not _native_enabled():
        return None
    try:
        from .fastdet import _load_pybind
        mod = _load_pybind()
        if mod is not None and hasattr(mod, "PlateDetectorNative") and hasattr(mod, "PlateRecognizerNative"):
            _NATIVE_MOD = mod
        else:
            log.info("车牌原生零拷贝接口不可用，回退 Python rknnlite")
    except Exception as exc:
        log.debug("加载车牌原生零拷贝模块失败: %s", exc)
    return _NATIVE_MOD


def _rga_crop_nv12_bgr(fd: int, sw: int, sh: int, sx: int, sy: int, cw: int, ch: int):
    """RGA 从 NV12 dma-buf 直接裁出车辆 BGR 图（不经 Python 整帧转换）。

    返回 contiguous uint8 HxWx3 BGR 数组；原生模块不可用或 RGA 失败返回 None，
    调用方回退原来的 PyAV 快照裁图路径。
    """
    mod = _native_module()
    fn = getattr(mod, "crop_nv12_fd_bgr", None) if mod is not None else None
    if fn is None:
        return None
    try:
        return fn(int(fd), int(sw), int(sh), int(sx), int(sy), int(cw), int(ch))
    except Exception as exc:
        log.debug("RGA NV12 fd 裁图失败: %s", exc)
        return None


def _plate_core_mask_int() -> int:
    """把既有核掩码环境变量转成 RKNN C API 的 bitmask（默认 NPU_CORE_0）。"""
    try:
        from .rknn_backend import is_single_core_npu
        if is_single_core_npu():
            return 0
    except Exception:
        pass
    name = (os.environ.get("CCTV_PLATE_CORE") or "NPU_CORE_0").strip().upper()
    if not name.startswith("NPU_CORE_"):
        name = "NPU_CORE_" + name.replace("NPU_", "")
    return {
        "NPU_CORE_AUTO": 0, "NPU_CORE_0": 1, "NPU_CORE_1": 2, "NPU_CORE_2": 4,
        "NPU_CORE_0_1": 3, "NPU_CORE_0_1_2": 7, "NPU_CORE_ALL": 0xFFFF,
    }.get(name, 1)


def _new_native_runner(path: Path, is_det: bool):
    mod = _native_module()
    if mod is None or path.suffix.lower() != ".rknn":
        return None
    try:
        mask = _plate_core_mask_int()
        if is_det:
            return mod.PlateDetectorNative(str(path), mask)
        return mod.PlateRecognizerNative(str(path), mask, list(_pr.active_charset()))
    except Exception as exc:
        log.warning("车牌%s原生零拷贝初始化失败，回退 Python rknnlite: %s",
                    "检测" if is_det else "识别", exc)
        return None


def _open_plate_runner(path: Path, kind_hint: str, label: str, is_det: bool):
    """打开车牌边缘模型：rknn 优先原生零拷贝，失败回退 rknnlite/ONNX。"""
    if kind_hint == "rknn":
        native = _new_native_runner(path, is_det)
        if native is not None:
            log.info("%s后端: RKNN 原生零拷贝（%s）", label, path.name)
            return native, "rknn"
    from .edge_infer import open_runner_path
    return open_runner_path(path, label=label, **_plate_core_kwargs())


_POSE_FALLBACK = None
_POSE_FALLBACK_LOCK = threading.Lock()


def _pose_fallback_runner():
    """原生零拷贝检测失败时（如极小裁图超出 RGA 缩放范围）懒加载 rknnlite 兜底。"""
    global _POSE_FALLBACK
    if _POSE_FALLBACK is not None:
        return _POSE_FALLBACK
    with _POSE_FALLBACK_LOCK:
        if _POSE_FALLBACK is None:
            try:
                from .edge_infer import open_runner_path
                runner, kind = open_runner_path(POSE_RKNN, label="车牌检测(回退)", **_plate_core_kwargs())
                if runner is not None and kind == "rknn":
                    _POSE_FALLBACK = runner
                elif runner is not None:
                    runner.release()
            except Exception as exc:
                log.warning("车牌检测回退后端加载失败: %s", exc)
    return _POSE_FALLBACK


def _warmup_edge_runner(runner, kind: str, is_det: bool, det_size: int) -> None:
    if is_det:
        blank = np.zeros((det_size, det_size, 3), dtype=np.uint8)
        if hasattr(runner, "detect_bgr"):
            runner.detect_bgr(blank, 0.99)
        else:
            from .edge_infer import yolo_input
            runner.infer(yolo_input(blank, kind))
    else:
        blank = np.zeros((REC_INPUT_H, REC_INPUT_W, 3), dtype=np.uint8)
        if hasattr(runner, "recognize_bgr"):
            runner.recognize_bgr(blank)
        else:
            runner.infer(_rec_input(blank, kind))


def __getattr__(name: str):
    """兼容按属性读取 plate.last_weak（线程内最近一次检测的弱检出）。"""
    if name == "last_weak":
        return get_last_weak()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_last_weak() -> list[dict]:
    """当前线程最近一次 recognize_crop 收集到的弱检出（相对 crop 归一化坐标）。"""
    return list(getattr(_tls, "last_weak", []) or [])


def get_last_status() -> tuple[bool, bool]:
    """当前线程最近一次识别是否「定位到车牌」与「读出合法车牌」，用于筛选难例上传。"""
    return (bool(getattr(_tls, "located", False)),
            bool(getattr(_tls, "decoded", False)))


def set_last_status(located: bool, decoded: bool) -> None:
    """未走 recognize_crop 的路径（如复用上轮车牌框）也要写状态，避免沿用上一辆车的判断。"""
    _tls.located = bool(located)
    _tls.decoded = bool(decoded)


# ---------- 诊断统计：定位不准时先量化「是没框到、框到读错、还是格式被判错」 ----------

STAT_NAMES = {
    "event": "定位轮次",
    "located": "定位成功",
    "no_detect": "未定位",
    "small_skip": "车牌太小跳过",
    "det_error": "检测异常",
    "crop_too_small": "车辆太小跳过",
    "rec_fail": "定位到但读不出",
    "ok": "读出合法车牌",
}
_stat_lock = threading.Lock()
_stats: dict[str, int] = {}
_stat_last = time.time()
STAT_INTERVAL = 30.0


def log_stats(final: bool = False) -> None:
    """输出一次诊断汇总。final=True 立即打印并清空，否则仅在超过 STAT_INTERVAL 时打印。"""
    global _stat_last
    with _stat_lock:
        now = time.time()
        if not final and now - _stat_last < STAT_INTERVAL:
            return
        _stat_last = now
        snap = dict(_stats)
        _stats.clear()
    rounds = snap.get("event", 0)
    located = snap.get("located", 0)
    decoded = snap.get("ok", 0)
    if not rounds:
        return
    part = " | ".join(
        f"{name} {snap.get(k, 0)}" for k, name in STAT_NAMES.items() if snap.get(k)
    )
    log.info(
        "车牌诊断(近%.0fs) 定位%d轮 定位成功率%.0f%% 识别成功率%.0f%% → %s",
        STAT_INTERVAL, rounds, located * 100 / rounds, decoded * 100 / rounds, part,
    )
    if decoded == 0 and located:
        log.info("车牌诊断: 定位成功但一次都没读出合法车牌，优先检查清晰度/字符模型")


def bump(key: str) -> None:
    """累加一次诊断计数；每 STAT_INTERVAL 秒最多输出一次汇总，避免日志刷屏。"""
    with _stat_lock:
        _stats[key] = _stats.get(key, 0) + 1
    log_stats()


def get_stats() -> dict[str, int]:
    with _stat_lock:
        return dict(_stats)


def _pose_weights_path() -> Path:
    """yolo26n 车牌检测权重优先，缺失时回退旧版 yolo26s 权重。"""
    if POSE_WEIGHTS.exists() or not LEGACY_POSE_WEIGHTS.exists():
        return POSE_WEIGHTS
    return LEGACY_POSE_WEIGHTS


def _detect_weights() -> Path | None:
    """优先用带 4 角点的新版检测权重（可直接透视校正），缺失时退回旧版。"""
    if POSE_WEIGHTS.exists() or LEGACY_POSE_WEIGHTS.exists():
        return _pose_weights_path()
    if DETECT_WEIGHTS.exists():
        return DETECT_WEIGHTS
    return None


def _edge_plan() -> tuple[str, str]:
    """返回 (车牌检测, 车牌识别) 的边缘推理后端：'rknn' | 'onnx' | ''（走 PyTorch）。"""
    from .edge_infer import backend_plan
    return (
        backend_plan(POSE_RKNN, POSE_ONNX, force_env="CCTV_PLATE_BACKEND"),
        backend_plan(REC_RKNN, REC_ONNX, force_env="CCTV_PLATE_BACKEND"),
    )


def _edge_env_active() -> bool:
    """按运行环境判断是否属于边缘后端（不看模型文件是否已下载）。"""
    from .edge_infer import backend_env
    return bool(backend_env("CCTV_PLATE_BACKEND"))


def _edge_active() -> bool:
    return _edge_det is not None or _edge_env_active()


def _bands_enabled() -> bool:
    """分带二次扫描开关（CCTV_PLATE_BANDS=0/off 关闭）；用于评估/降低 OCR 抢 NPU。"""
    return str(os.environ.get("CCTV_PLATE_BANDS", "1")).strip().lower() not in (
        "0", "off", "false", "no")


def _light_ocr() -> bool:
    """当前设备是否属于轻量化 OCR 档位（单核 NPU / 小内存设备）。

    这类设备上 CRNN 多路 TTA、分带二次扫描会和整车检测抢同一个 NPU/CPU，
    需要关闭；多核 NPU / GPU 等强设备保持完整识别策略。
    """
    try:
        from . import hardware
        return bool(hardware.policy().get("light_ocr"))
    except Exception:
        return _edge_rec is not None or _edge_det is not None


def available() -> bool:
    if _edge_env_active():
        # 边缘环境：检测与识别各至少有一种可用格式即可加载（另一路走 ONNX 兜底）
        return (POSE_RKNN.exists() or POSE_ONNX.exists()) and (REC_RKNN.exists() or REC_ONNX.exists())
    if not REC_WEIGHTS.exists() or _detect_weights() is None:
        return False
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


_sha_cache: dict[tuple[str, float, int], str] = {}


def _file_sha256(path: Path) -> str:
    """权重文件 sha256。按 (路径, mtime, size) 缓存：/api/status 每 800ms 轮询
    一次，64MB 的车牌检测权重每次都重算会持续占磁盘、拖慢状态响应。"""
    import hashlib
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return ""
    key = (str(p), st.st_mtime, st.st_size)
    cached = _sha_cache.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    # 只保留同一文件的最新条目，避免长期运行缓存增长
    for k in [k for k in _sha_cache if k[0] == key[0]]:
        _sha_cache.pop(k, None)
    _sha_cache[key] = digest
    return digest


def _mtime_date(path: Path | None) -> str:
    """权重文件的日期（本地文件修改时间，YYYY-MM-DD）。"""
    if not path:
        return ""
    try:
        return time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime))
    except OSError:
        return ""


def model_info() -> dict:
    """当前车牌模型版本信息：权重文件没有版本号，用 sha256 前 12 位当指纹，
    另附文件日期便于判断版本新旧。边缘后端激活时回报 .rknn/.onnx 模型名。"""
    det_kind, rec_kind = _edge_plan()
    if _edge_env_active():
        # 边缘环境里模型可能还没被云端下发：按环境后端先回报目标文件名
        from .edge_infer import backend_env
        env_kind = backend_env("CCTV_PLATE_BACKEND")
        det_kind = det_kind or env_kind
        rec_kind = rec_kind or env_kind
    if det_kind and rec_kind:
        det = POSE_ONNX if det_kind == "onnx" else POSE_RKNN
        rec = REC_ONNX if rec_kind == "onnx" else REC_RKNN
        backend = "rknn" if "rknn" in (det_kind, rec_kind) else "onnx"
    else:
        det = _detect_weights()
        rec = REC_WEIGHTS
        backend = "torch"
    info = {
        "plate_det_model": det.name if det else "",
        "plate_det_sha": _file_sha256(det)[:12] if det and det.exists() else "",
        "plate_det_date": _mtime_date(det) if det else "",
        "plate_rec_model": rec.name if rec and rec.exists() else "",
        "plate_rec_sha": _file_sha256(rec)[:12] if rec and rec.exists() else "",
        "plate_rec_date": _mtime_date(rec) if rec else "",
        "plate_backend": backend,
    }
    return info


def _load_recognizer(device, weights_path: Path):
    import torch
    from .plate_net import myNet_ocr_color

    ckpt = torch.load(str(weights_path), map_location=device)
    state = ckpt.get("state_dict", ckpt)
    # 输出类别数（字符集长度）以权重为准，兼容 CN/KR/JP 各自字符集
    num_classes = 0
    try:
        w = state.get("newCnn.weight") if hasattr(state, "get") else None
        if w is not None:
            num_classes = int(w.shape[0])
    except Exception:
        num_classes = 0
    if num_classes <= 0:
        num_classes = len(_pr.active_charset())
    net = myNet_ocr_color(
        num_classes=num_classes, export=True,
        cfg=ckpt.get("cfg"), color_num=len(COLORS),
    )
    net.load_state_dict(state, strict=False)
    return net.to(device).eval()


def _rec_input(x_bgr: np.ndarray, kind: str) -> np.ndarray:
    """CRNN 输入：RKNN 用 uint8 BGR NHWC(1,H,W,3)（归一化写在模型里），ONNX 用 float32 NCHW。"""
    x = cv2.resize(x_bgr, (REC_INPUT_W, REC_INPUT_H))
    if kind == "rknn":
        # RKNNLite 需要带 batch 维的 NHWC 输入，3 维会 inference 返回 None
        return np.ascontiguousarray(x[None])
    xf = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(xf.transpose(2, 0, 1)[None])


def _plate_core_kwargs() -> dict:
    """车牌 OCR 与主检测共用 NPU 核：多核 NPU 上默认把车牌模型绑到单核（NPU_CORE_0），
    避免 OCR 推理同时占用两个核、把主检测推理从 26ms 拖到 30ms+；
    CCTV_PLATE_CORE 可覆盖（如 NPU_CORE_1 / NPU_CORE_0_1）。单核 NPU 不设。"""
    try:
        from .rknn_backend import is_single_core_npu
        if is_single_core_npu():
            return {}
    except Exception:
        return {}
    return {"core_env": "CCTV_PLATE_CORE", "default_mask": "NPU_CORE_0"}


def _init_edge() -> bool:
    """加载 RKNN/ONNX 车牌检测 + CRNN 识别，替代 PyTorch（板端无 torch 也能跑）。"""
    global _edge_det, _edge_rec, _edge_det_kind, _edge_rec_kind
    global _edge_det_size, _edge_det_names, _edge_det_sha, _edge_rec_sha
    from .edge_infer import backend_plan, load_meta

    det_plan = backend_plan(POSE_RKNN, POSE_ONNX, force_env="CCTV_PLATE_BACKEND")
    rec_plan = backend_plan(REC_RKNN, REC_ONNX, force_env="CCTV_PLATE_BACKEND")
    if not det_plan or not rec_plan:
        return False
    det_path = POSE_RKNN if det_plan == "rknn" else POSE_ONNX
    rec_path = REC_RKNN if rec_plan == "rknn" else REC_ONNX
    det_runner, det_kind = _open_plate_runner(det_path, det_plan, "车牌检测", True)
    if det_runner is None:
        return False
    try:
        rec_runner, rec_kind = _open_plate_runner(rec_path, rec_plan, "车牌识别", False)
    except Exception:
        rec_runner, rec_kind = None, ""
    if rec_runner is None:
        try:
            det_runner.release()
        except Exception:
            pass
        return False
    meta = load_meta(POSE_META)
    names = meta.get("names") or {0: "single", 1: "double"}
    _edge_det = det_runner
    _edge_rec = rec_runner
    _edge_det_kind = det_kind
    _edge_rec_kind = rec_kind
    _edge_det_size = int(meta.get("imgsz") or 640)
    _edge_det_names = names
    _edge_det_sha = _file_sha256(Path(det_runner.path))
    _edge_rec_sha = _file_sha256(Path(rec_runner.path))
    # 预热一次，把 NPU 运行时初始化耗时挪到模型加载阶段
    try:
        _warmup_edge_runner(det_runner, det_kind, True, _edge_det_size)
        _warmup_edge_runner(rec_runner, rec_kind, False, _edge_det_size)
    except Exception as exc:
        log.warning("车牌边缘模型预热失败: %s", exc)
    log.info("车牌模型加载完成（检测 %s[%s]，识别 %s[%s]）",
             Path(det_runner.path).name, det_kind, Path(rec_runner.path).name, rec_kind)
    return True


def _get():
    global _detector, _recognizer, _device, _failed
    if _detector is not None or _failed:
        return _detector
    if _edge_det is not None and _edge_rec is not None:
        return _edge_det
    with _lock:
        if _detector is not None or _failed:
            return _detector
        if _edge_det is not None and _edge_rec is not None:
            return _edge_det
        if _edge_env_active():
            # 边缘环境：云端按 det → pdet → rec 逐个下发，检测/识别可能先后到达；
            # 按已落盘的文件补齐 runner，缺任意一个都保持“等待下发”，不回退 PyTorch（板端没有 torch）
            if _ensure_edge_loaded():
                return _edge_det
            log.info("车牌边缘模型尚未就绪（等待云端同步下发）")
            return None
        if not available():
            _failed = True
            log.warning("车牌专用模型缺失，车牌改用通用 OCR")
            return None
        try:
            if _init_edge():
                return _edge_det
            import torch
            from ultralytics import YOLO
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            weights = _detect_weights()
            _detector = YOLO(str(weights))
            _recognizer = _load_recognizer(_device, REC_WEIGHTS)
            log.info("车牌模型加载完成（%s，检测 %s）", _device, weights.name)
        except Exception as exc:
            if _edge_env_active():
                log.warning("车牌边缘模型加载失败（等待模型下发后重试）: %s", exc)
                return None
            _failed = True
            log.warning("车牌模型加载失败，车牌改用通用 OCR: %s", exc)
    return _detector if _detector is not None else _edge_det


def _ensure_edge_loaded() -> bool:
    """按 models/rknn 下已落盘的文件补齐边缘车牌检测 / 识别 runner。

    云端首次下发时检测与识别模型分两步到达：先到的先加载保留，
    另一个到位后即可组成完整可用的车牌模型，不会被当成“未就绪”回滚。
    """
    if _edge_det is None and (POSE_RKNN.exists() or POSE_ONNX.exists()):
        _reload_edge_detector(POSE_RKNN if POSE_RKNN.exists() else POSE_ONNX)
    if _edge_rec is None and (REC_RKNN.exists() or REC_ONNX.exists()):
        _reload_edge_recognizer(REC_RKNN if REC_RKNN.exists() else REC_ONNX)
    return _edge_det is not None and _edge_rec is not None


def _reload_edge_recognizer(path: Path) -> bool:
    global _edge_rec, _edge_rec_kind, _edge_rec_sha, _edge_last_error
    if not path.exists():
        _edge_last_error = f"识别模型文件不存在: {path.name}"
        log.warning("车牌识别模型文件不存在: %s", path)
        return False
    try:
        same = (getattr(_edge_rec, "path", None) is not None
                and Path(_edge_rec.path).resolve() == path.resolve())
        if same and _edge_rec_sha and _edge_rec_sha == _file_sha256(path):
            log.info("车牌识别模型文件未变化，跳过重复加载: %s", path.name)
            return True
    except OSError:
        pass
    runner = None
    try:
        kind_hint = "rknn" if path.suffix.lower() == ".rknn" else "onnx"
        runner, kind = _open_plate_runner(path, kind_hint, "车牌识别", False)
        if runner is None:
            raise RuntimeError("无可用车牌识别推理后端")
        _warmup_edge_runner(runner, kind, False, 640)
    except Exception as exc:
        _edge_last_error = f"识别模型加载/预热失败: {exc}"
        log.warning("车牌识别边缘模型热更新失败，保留旧模型: %s", exc)
        if runner is not None:
            try:
                runner.release()
            except Exception:
                pass
        return False
    new_sha = _file_sha256(path)
    with _lock:
        old = _edge_rec
        _edge_rec = runner
        _edge_rec_kind = kind
        _edge_rec_sha = new_sha
    if old is not None:
        try:
            old.release()
        except Exception:
            pass
    _edge_last_error = ""
    log.info("车牌识别模型已热更新（%s）：%s", kind, path.name)
    return True


def _reload_edge_detector(path: Path) -> bool:
    global _edge_det, _edge_det_kind, _edge_det_size, _edge_det_names, _edge_det_sha
    global _edge_last_error
    if not path.exists():
        _edge_last_error = f"检测模型文件不存在: {path.name}"
        log.warning("车牌检测模型文件不存在: %s", path)
        return False
    try:
        same = (getattr(_edge_det, "path", None) is not None
                and Path(_edge_det.path).resolve() == path.resolve())
        if same and _edge_det_sha and _edge_det_sha == _file_sha256(path):
            log.info("车牌检测模型文件未变化，跳过重复加载: %s", path.name)
            return True
    except OSError:
        pass
    runner = None
    try:
        from .edge_infer import load_meta
        kind_hint = "rknn" if path.suffix.lower() == ".rknn" else "onnx"
        runner, kind = _open_plate_runner(path, kind_hint, "车牌检测", True)
        if runner is None:
            raise RuntimeError("无可用车牌检测推理后端")
        meta = load_meta(POSE_META)
        names = meta.get("names") or _edge_det_names
        size = int(meta.get("imgsz") or _edge_det_size)
        _warmup_edge_runner(runner, kind, True, size)
    except Exception as exc:
        _edge_last_error = f"检测模型加载/预热失败: {exc}"
        log.warning("车牌检测边缘模型热更新失败，保留旧模型: %s", exc)
        if runner is not None:
            try:
                runner.release()
            except Exception:
                pass
        return False
    new_sha = _file_sha256(path)
    with _lock:
        old = _edge_det
        _edge_det = runner
        _edge_det_kind = kind
        _edge_det_size = size
        _edge_det_names = names
        _edge_det_sha = new_sha
    if old is not None:
        try:
            old.release()
        except Exception:
            pass
    _edge_last_error = ""
    log.info("车牌检测模型已热更新（%s）：%s", kind, path.name)
    return True


def reload_recognizer(weights_path: Path | None = None) -> bool:
    """热更新字符识别模型（云端下发新权重后调用）；失败时保留旧模型。"""
    global _recognizer, _device, _failed
    if _edge_active():
        path = Path(weights_path) if weights_path else REC_RKNN
        return _reload_edge_recognizer(path)
    path = Path(weights_path) if weights_path else REC_WEIGHTS
    with _lock:
        try:
            import torch
            if _device is None:
                _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            net = _load_recognizer(_device, path)
            _recognizer = net
            _failed = False
            log.info("车牌识别模型已热更新：%s", path.name)
            return True
        except Exception as exc:
            log.warning("车牌识别模型热更新失败，保留旧模型: %s", exc)
            return False


def reload_detector(weights_path: Path | None = None) -> bool:
    """热更新车牌检测模型（YOLO-pose，云端下发新权重后调用）；失败时保留旧模型。"""
    global _detector, _recognizer, _device, _failed
    if _edge_active():
        path = Path(weights_path) if weights_path else POSE_RKNN
        return _reload_edge_detector(path)
    path = Path(weights_path) if weights_path else _pose_weights_path()
    with _lock:
        try:
            import torch
            from ultralytics import YOLO
            if _device is None:
                _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = YOLO(str(path))
            # 预热一次，确认新权重可正常推理（pose 模型同时校验关键点头）
            warm_kw = {
                "imgsz": 320,
                "device": 0 if _device.type == "cuda" else "cpu", "verbose": False,
            }
            if _device.type == "cuda":
                warm_kw["quantize"] = 16
            model.predict(np.zeros((64, 64, 3), dtype=np.uint8), **warm_kw)
            if _recognizer is None and REC_WEIGHTS.exists():
                _recognizer = _load_recognizer(_device, REC_WEIGHTS)
            _detector = model
            _failed = False
            log.info("车牌检测模型已热更新：%s", path.name)
            return True
        except Exception as exc:
            log.warning("车牌检测模型热更新失败，保留旧模型: %s", exc)
            return False


def warmup() -> None:
    threading.Thread(target=_get, daemon=True).start()


def _split_merge(img: np.ndarray) -> np.ndarray:
    """双层车牌拆成上下两行再横向拼接，变回单行。"""
    h = img.shape[0]
    upper = img[0:int(5 / 12 * h), :]
    lower = img[int(1 / 3 * h):, :]
    if upper.size == 0 or lower.size == 0:
        return img
    upper = cv2.resize(upper, (lower.shape[1], lower.shape[0]))
    return np.hstack((upper, lower))


def _warp(img: np.ndarray, pts) -> np.ndarray | None:
    """按 4 角点（左上、右上、右下、左下）做透视校正，把斜视车牌拉正。

    角点不可靠时返回 None，调用方回退到矩形裁剪。
    """
    h, w = img.shape[:2]
    quad = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    if not np.all(np.isfinite(quad)):
        return None
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    if cv2.contourArea(quad.reshape(-1, 1, 2)) < 40:
        return None
    tl, tr, br, bl = quad
    width = max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))
    height = max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))
    tw, th = int(round(width)), int(round(height))
    if tw < MIN_PLATE_W or th < MIN_PLATE_H:
        return None
    if tw > 8 * w or th > 8 * h:  # 角点明显错乱，投影尺寸不合理
        return None
    dst = np.array(
        [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, matrix, (tw, th))


def _enhance(img: np.ndarray) -> np.ndarray:
    """低分辨率/压缩模糊的小车牌：CLAHE 提升对比度 + 反锐化，帮助字符边缘。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 2.0, blur, -1.0, 0)


def _gray_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _flatten(img: np.ndarray) -> np.ndarray:
    """去掉灰尘/污渍/阴影造成的低频灰度不均：除以背景估计，再 CLAHE + 反锐化。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    k = max(5, (min(h, w) // 4) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    bg = np.maximum(bg, 1)
    flat = cv2.divide(gray, bg, scale=128)
    flat = cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)
    flat = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(flat)
    blur = cv2.GaussianBlur(flat, (0, 0), 2)
    sharp = cv2.addWeighted(flat, 2.0, blur, -1.0, 0)
    return _gray_bgr(sharp)


def _iter_tophat_candidates(img: np.ndarray):
    """惰性生成顶帽候选：白顶帽对应亮字（蓝牌），黑顶帽取反后对应暗字（黄/绿/白牌）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    k = max(5, (int(h * 0.35) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        th = cv2.morphologyEx(gray, op, kernel)
        th = cv2.normalize(th, None, 0, 255, cv2.NORM_MINMAX)
        if op == cv2.MORPH_BLACKHAT:
            th = cv2.bitwise_not(th)
        blur = cv2.GaussianBlur(th, (0, 0), 2)
        th = cv2.addWeighted(th, 1.6, blur, -0.6, 0)
        yield _gray_bgr(th)


def _tophat_candidates(img: np.ndarray):
    return list(_iter_tophat_candidates(img))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-9)


def _forward_edge(roi: np.ndarray):
    """RKNN/ONNX 版 CRNN 推理，输出格式与 PyTorch 路径一致。"""
    if hasattr(_edge_rec, "recognize_bgr"):
        x = cv2.resize(roi, (REC_INPUT_W, REC_INPUT_H))
        with _lock:
            text, conf, cidx, cconf = _edge_rec.recognize_bgr(x)
        ci = int(cidx)
        if not (0 <= ci < len(COLORS)):
            ci = 0
        return text, float(conf), COLORS[ci], float(cconf)
    inp = _rec_input(roi, _edge_rec_kind)
    with _lock:
        outs = _edge_rec.infer(inp)
    chars_str = _pr.active_charset()
    n_chars = len(chars_str)
    chars = None
    colors = None
    for out in outs:
        arr = np.asarray(out)
        if arr.ndim >= 1 and arr.shape[-1] == n_chars:
            chars = arr
        elif arr.ndim >= 1 and arr.shape[-1] == len(COLORS):
            colors = arr
    if chars is None or colors is None:
        chars, colors = np.asarray(outs[0]), np.asarray(outs[1])
    probs = _softmax(chars.reshape(-1, n_chars), axis=-1)
    cprobs = _softmax(colors.reshape(-1, len(COLORS)), axis=-1)
    idx = probs.argmax(-1)
    p_all = probs[np.arange(len(idx)), idx]
    text, confs, prev = "", [], 0
    for i, k in enumerate(idx):
        if k != 0 and k != prev and int(k) < n_chars:
            text += chars_str[int(k)]
            confs.append(float(p_all[i]))
        prev = k
    conf = min(confs) if confs else 0.0
    color_idx = int(cprobs[0].argmax())
    return text, conf, COLORS[color_idx], float(cprobs[0][color_idx])


def _forward(roi: np.ndarray):
    """单次 CRNN 推理 → (文本, 最小字符置信度, 颜色, 颜色置信度)。"""
    if _edge_rec is not None:
        return _forward_edge(roi)
    import torch

    x = cv2.resize(roi, (168, 48)).astype(np.float32)
    x = (x / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(_device)
    with torch.no_grad():
        preds, color_preds = _recognizer(tensor)
        preds = torch.softmax(preds, dim=-1)
        prob, idx = preds.max(dim=-1)
        color_preds = torch.softmax(color_preds, dim=-1)
        color_prob, color_idx = color_preds.max(dim=-1)
    idx = idx.view(-1).cpu().numpy()
    prob = prob.view(-1).cpu().numpy()

    chars_str = _pr.active_charset()
    n_chars = len(chars_str)
    text, confs, prev = "", [], 0
    for i, k in enumerate(idx):
        if k != 0 and k != prev and int(k) < n_chars:
            text += chars_str[int(k)]
            confs.append(float(prob[i]))
        prev = k
    conf = min(confs) if confs else 0.0
    return text, conf, COLORS[int(color_idx.item())], float(color_prob.item())


def _score(text: str, conf: float, color: str = "") -> float:
    """结果打分：按国家（CN/KR/JP）给格式合法、长度合理的候选加分。"""
    score = conf
    code = _pr.rule_country()
    if code != "CN":
        if _pr.text_ok(text, code):
            score += 0.06
        n = len(text)
        if code == "KR":
            if 7 <= n <= 8:
                score += 0.02
            elif n >= 9:
                score -= 0.12
        else:  # JP：地区名(1~4)+分类号(2~3)+假名(1)+序号(4) ≈ 8~12 位
            if 8 <= n <= 12:
                score += 0.02
            elif n > 12:
                score -= 0.12
        return score
    # CN：省份汉字、挂/学/警后缀、7~8 位标准长度、颜色与牌型一致都加分
    if text and text[0] in _pr.CN_PROVINCES:
        score += 0.06
    if text and text[-1] in _pr.CN_SUFFIX:
        score += 0.03
    n = len(text)
    if 7 <= n <= 8:
        score += 0.02
    elif n >= 9:
        score -= 0.12  # 中文车牌最长 8 位，超长基本是多读了字符
    # 新能源绿牌 8 位，蓝/黄/黑/白普通牌 7 位
    if color == "绿色" and n == 8:
        score += 0.04
    elif color in ("蓝色", "黄色", "黑色", "白色") and n == 7:
        score += 0.04
    elif color == "绿色" and n == 7:
        score -= 0.03
    return score


def _iter_tta_candidates(roi: np.ndarray):
    """惰性生成 TTA 候选；调用方拿到高置信合法结果即可提前停止，避免无谓的
    OpenCV 增强和多次 CRNN 推理（RK3576 上每次 CRNN 都可能要等主检测的 NPU 核）。"""
    yield _forward(_enhance(roi))
    yield _forward(_flatten(roi))
    if roi.shape[0] >= 16 and roi.shape[1] >= 24:
        for cand in _iter_tophat_candidates(roi):
            yield _forward(cand)
    if roi.shape[0] <= 90:
        # 小牌先 2 倍放大再做增强/去灰，避免 CRNN 直接插值把字符边缘抹平
        up = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        yield _forward(_enhance(up))
        if roi.shape[0] <= 60:
            yield _forward(_flatten(up))
    if USE_SR and roi.shape[0] <= 60:
        try:
            from . import sr as sr_mod
            up = sr_mod.upscale(roi)
        except Exception as exc:
            log.debug("超分失败: %s", exc)
            up = None
        if up is not None:
            yield _forward(up)


def _tta_candidates(roi: np.ndarray):
    return list(_iter_tta_candidates(roi))


def _rank(text: str, conf: float, color: str = ""):
    """候选排序键：格式合法优先，其次按 _score 打分。

    脏污车牌上 CRNN 可能对乱码给出很高置信度，不能让它压过格式合法的结果。
    """
    return (_text_ok(text), _score(text, conf, color))


def _pick(candidates):
    """按 _rank 选最优候选；颜色固定用原图那一路，避免增强/超分导致颜色抖动。"""
    color, cconf = candidates[0][2], candidates[0][3]
    best = max(
        candidates,
        key=lambda r: _rank(r[0].replace("#", ""), r[1], color),
    )
    return best[0].replace("#", ""), best[1], color, cconf


def _recognize_candidates(base, body):
    """在基线结果基础上按需惰性跑 TTA，遇到高置信合法结果立即停止。

    颜色固定取基线那一路（与 _pick 一致），避免增强/放大导致颜色抖动。
    """
    color, cconf = base[2], base[3]
    if _light_ocr():
        return base[0].replace("#", ""), base[1], color, cconf
    best = base
    best_key = _rank(base[0].replace("#", ""), base[1], color)

    def consider(cand):
        nonlocal best, best_key
        key = _rank(cand[0].replace("#", ""), cand[1], color)
        if key > best_key:
            best, best_key = cand, key
        return bool(_text_ok(cand[0]) and cand[1] >= ACCEPT_CONF)

    if consider(base):
        return best[0].replace("#", ""), best[1], color, cconf
    for cand in _iter_tta_candidates(body):
        if consider(cand):
            break
    return best[0].replace("#", ""), best[1], color, cconf


def _recognize_best(rect_body, warp_body=None):
    """矩形裁剪是基线；透视校正只在矩形读不出有效车牌时作为补救。

    这样角点不准或校正后边缘被裁掉时不会比原来更差，斜视车牌仍有额外机会。
    基础结果已经读出合法车牌且置信度达标时不再跑增强/放大等 TTA：轻量化设备
    （RK3568 单核 NPU 等）每次多跑 4~6 路 CRNN 会和整车检测抢算力，把检测帧率拖到 1~2 FPS。
    """
    base = _forward(rect_body)
    if _text_ok(base[0]) and base[1] >= ACCEPT_CONF:
        return base
    text, conf, color, cconf = _recognize_candidates(base, rect_body)
    if warp_body is None or (_text_ok(text) and conf >= ACCEPT_CONF):
        return text, conf, color, cconf

    w_base = _forward(warp_body)
    if _text_ok(w_base[0]) and w_base[1] >= 0.85:
        w_text, w_conf, w_color, w_cconf = w_base
    else:
        w_text, w_conf, w_color, w_cconf = _recognize_candidates(w_base, warp_body)
    if _rank(w_text, w_conf, w_color) > _rank(text, conf, color):
        return w_text, w_conf, w_color, w_cconf
    return text, conf, color, cconf


def _preview(roi: np.ndarray) -> bytes:
    # 只做轻量插值放大：Real-ESRGAN 在 CPU 上每框要几十毫秒，会拖慢定位；
    # 云端已有专门的清晰化/修复入口，这里保持快速出图。
    img = roi
    scale = min(6.0, max(1.0, 300.0 / max(1, img.shape[1])))
    if scale > 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok else b""


def _native_jpeg(roi: np.ndarray) -> bytes:
    """车牌区域原分辨率裁剪（不缩放、不插值放大），作为最高画质标注样本上传。"""
    if roi is None or getattr(roi, "size", 0) == 0:
        return b""
    ok, buf = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes() if ok else b""


def _text_ok(text: str) -> bool:
    """严格格式校验：按当前车牌国家规则（CN/KR/JP，见 app/plate_rules.py）。"""
    return _pr.text_ok(text)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _detect_boxes(img: np.ndarray, min_conf: float, imgsz: int,
                  fd_ctx=None, rect=None):
    """跑一次车牌定位，返回 (boxes_xyxy, confs, cls_ids, quads) 四个列表。

    quads 为每个框的 4 个角点 [[x,y]×4]，旧版无关键点权重时为 None。
    fd_ctx 非空时（NV12 dma-buf 帧零拷贝，见 relay._grab_fast_fd）优先让 RGA
    直接从帧 fd 裁剪盒区域送入模型，跳过车辆 BGR numpy；失败回退 detect_bgr。
    rect 为 img 在源帧中的像素矩形 (sx, sy, scw, sch)，仅在 fd_ctx 路径使用。
    """
    if _edge_det is not None:
        if fd_ctx is not None and rect is not None and hasattr(_edge_det, "detect_nv12_fd"):
            try:
                sx, sy, scw, sch = (int(round(float(v))) for v in rect)
                with _lock:
                    dets = _edge_det.detect_nv12_fd(
                        int(fd_ctx["fd"]), int(fd_ctx["w"]), int(fd_ctx["h"]),
                        int(fd_ctx.get("hs") or fd_ctx["w"]),
                        int(fd_ctx.get("vs") or fd_ctx["h"]),
                        sx, sy, scw, sch, float(min_conf))
                boxes = [d[2] for d in dets]
                confs = [d[1] for d in dets]
                clss = [d[0] for d in dets]
                quads = [d[3] for d in dets] if dets else None
                return boxes, confs, clss, quads
            except Exception as exc:
                log.debug("NV12 fd 车牌检测失败，回退 BGR 路径: %s", exc)
        if hasattr(_edge_det, "detect_bgr"):
            try:
                with _lock:
                    dets = _edge_det.detect_bgr(img, min_conf)
                boxes = [d[2] for d in dets]
                confs = [d[1] for d in dets]
                clss = [d[0] for d in dets]
                quads = [d[3] for d in dets] if dets else None
                return boxes, confs, clss, quads
            except Exception as exc:
                log.warning("车牌检测原生零拷贝失败，回退 rknnlite: %s", exc)
                fb = _pose_fallback_runner()
                if fb is None:
                    raise
                from .edge_infer import decode_pose, letterbox, yolo_input
                lb, ratio, pad = letterbox(img, _edge_det_size)
                inp = yolo_input(lb, "rknn")
                with _lock:
                    outs = fb.infer(inp)
                dets = decode_pose(outs[0], ratio, pad, conf=min_conf, iou=0.7,
                                   num_classes=2, num_kpts=4)
                boxes = [d[2] for d in dets]
                confs = [d[1] for d in dets]
                clss = [d[0] for d in dets]
                quads = [d[3] for d in dets] if dets else None
                return boxes, confs, clss, quads
        from .edge_infer import decode_pose, letterbox, yolo_input
        lb, ratio, pad = letterbox(img, _edge_det_size)
        inp = yolo_input(lb, _edge_det_kind)
        with _lock:
            outs = _edge_det.infer(inp)
        dets = decode_pose(outs[0], ratio, pad, conf=min_conf, iou=0.7,
                           num_classes=2, num_kpts=4)
        boxes = [d[2] for d in dets]
        confs = [d[1] for d in dets]
        clss = [d[0] for d in dets]
        quads = [d[3] for d in dets] if dets else None
        return boxes, confs, clss, quads
    kwargs = {
        "conf": min_conf, "imgsz": imgsz,
        "device": 0 if _device is not None and _device.type == "cuda" else "cpu",
        "verbose": False,
    }
    if _device is not None and _device.type == "cuda":
        kwargs["quantize"] = 16  # 显卡上 FP16 推理，实测比 FP32 快约 30%
    res = _detector.predict(img, **kwargs)[0]
    boxes = res.boxes
    box_list = boxes.xyxy.tolist()
    conf_list = boxes.conf.tolist()
    cls_list = boxes.cls.tolist()
    # 新版检测头会输出 4 个角点，用来做透视校正；旧版权重没有该字段
    kpts = getattr(res, "keypoints", None)
    quads = None
    if kpts is not None and kpts.xy is not None and len(kpts.xy) == len(boxes):
        quads = kpts.xy.cpu().numpy().tolist()
    return box_list, conf_list, cls_list, quads


def _detect_region(img: np.ndarray, offset, conf: float, imgsz: int = DETECT_SIZE,
                   weak: list | None = None, fd_ctx=None):
    """在一块区域里定位车牌（并尽量识别），返回结果列表。

    传入 weak 时，把低于正式阈值但高于 WEAK_CONF_RATIO 的候选框（含 4 角点）
    收集为弱检出，供云端人工审核标注；旧版权重没有角点时不收集。
    fd_ctx 非空时 img 来自同一 NV12 帧（RGA 裁剪），offset 即其在源帧中的左上角，
    可直接用 detect_nv12_fd 做零拷贝定位。
    """
    h, w = img.shape[:2]
    min_conf = max(0.05, conf * WEAK_CONF_RATIO)
    rect = None
    if fd_ctx is not None:
        try:
            rect = (int(round(float(offset[0]))), int(round(float(offset[1]))),
                    int(w), int(h))
        except Exception:
            rect = None
    t0 = time.perf_counter()
    try:
        box_list, conf_list, cls_list, quads = _detect_boxes(
            img, min_conf, imgsz, fd_ctx=fd_ctx, rect=rect)
    except Exception as exc:
        bump("det_error")
        log.warning("车牌检测失败: %s", exc)
        return []
    _timer.add("检测推理", time.perf_counter() - t0)

    ox, oy = offset
    out = []

    for i, (box, score, cls) in enumerate(zip(box_list, conf_list, cls_list)):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        double = int(cls) == 1
        if float(score) < conf:
            if weak is not None and quads is not None and bw >= 8 and bh >= 4:
                q = quads[i]
                weak.append({
                    "cls": "double" if double else "single",
                    "bbox": [x1 + ox, y1 + oy, bw, bh],
                    "quad": [[float(q[k][0]) + ox, float(q[k][1]) + oy] for k in range(4)],
                    "conf": round(float(score), 3),
                })
            continue
        if bw < MIN_PLATE_W or bh < MIN_PLATE_H:
            if weak is not None:
                # 只有「检出但太小」才记为太小；否则所有低置信度候选都会被误算进来
                weak.append({"_too_small": True})
            continue
        rect_roi = img[y1:y2, x1:x2]

        roi, warped = rect_roi, False
        if quads is not None:
            flat = _warp(img, quads[i])
            if flat is not None and flat.shape[1] >= MIN_PLATE_W:
                roi, warped = flat, True

        # 矩形裁剪走基线识别，透视校正只作为兜底路径
        rect_body = rect_roi if not double else _split_merge(rect_roi)
        warp_body = None
        if warped:
            warp_body = roi if not double else _split_merge(roi)

        text, tconf, color, cconf = "", 0.0, "", 0.0
        if rect_roi.shape[1] >= MIN_REC_W and rect_roi.shape[0] >= MIN_REC_H:
            t0 = time.perf_counter()
            text, tconf, color, cconf = _recognize_best(rect_body, warp_body)
            _timer.add("字符识别", time.perf_counter() - t0)

        ok = bool(text) and _text_ok(text)
        if not ok:
            # 先按「定位到了但没读出合法车牌」计入 rec_fail，避免成功+失败重复计；
            # 汇总时 rec_fail 就是「定位到但读不出」的总量
            bump("rec_fail")
            if text and not _text_ok(text):
                log.info("车牌格式校验不过: %r conf=%.2f det=%.2f", text, tconf, float(score))
        else:
            bump("ok")
        t0 = time.perf_counter()
        body = _split_merge(roi) if double else roi
        preview = _preview(body)
        raw = _native_jpeg(body)
        _timer.add("预览", time.perf_counter() - t0)
        quad = None
        if quads is not None:
            q = quads[i]
            quad = [
                [round(float(q[k][0]) + ox, 1), round(float(q[k][1]) + oy, 1)]
                for k in range(4)
            ]
        out.append({
            "text": text,
            "ok": ok,
            "valid": ok and tconf >= ACCEPT_CONF,
            "conf": round(tconf, 3),
            "color": color,
            "color_conf": round(cconf, 2),
            "det_conf": round(float(score), 3),
            "bbox": [x1 + ox, y1 + oy, bw, bh],
            "quad": quad,
            "image": preview,
            "raw_image": raw,
        })
    return out


def recognize_plate_box(crop: np.ndarray, bbox, offset=(0, 0), quad=None):
    """复用已定位的车牌框：只跑一次 CRNN，不再重跑车牌检测。

    仅当读出格式合法且置信度达标时返回结果，否则返回 None，由调用方回退
    完整的「检测 + 识别」流程，避免错误框导致结果变差。
    quad 为提示的整帧 4 角点，仅原样带回供跟踪投影使用。
    """
    if _get() is None or crop is None or crop.size == 0:
        return None
    x, y, w, h = (float(v) for v in bbox)
    ox, oy = offset
    fh, fw = crop.shape[:2]
    x1 = int(x - ox - w * 0.08)
    y1 = int(y - oy - h * 0.18)
    x2 = int(x - ox + w * 1.08)
    y2 = int(y - oy + h * 1.18)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 - x1 < MIN_REC_W or y2 - y1 < MIN_REC_H:
        return None
    roi = crop[y1:y2, x1:x2]
    t0 = time.perf_counter()
    text, conf, color, cconf = _forward(roi)
    _timer.add("复用框识别", time.perf_counter() - t0)
    if not (text and _text_ok(text) and conf >= ACCEPT_CONF):
        return None
    t0 = time.perf_counter()
    preview = _preview(roi)
    raw = _native_jpeg(roi)
    _timer.add("预览", time.perf_counter() - t0)
    return {
        "text": text,
        "ok": True,
        "valid": True,
        "conf": round(conf, 3),
        "color": color,
        "color_conf": round(cconf, 2),
        "det_conf": 0.0,
        "bbox": [round(float(v), 1) for v in bbox],
        "quad": quad,
        "image": preview,
        "raw_image": raw,
    }


def locate_crop(crop: np.ndarray, offset=(0, 0), conf: float = DETECT_CONF,
                imgsz: int = DETECT_SIZE, fd_ctx=None):
    """只定位车牌（不跑字符识别、不裁剪预览），用于已读好车牌后的位置刷新。

    与 recognize_crop 相同的整车/分带检测流程，但省掉 CRNN 识别（~100ms）与
    预览 JPEG 编码，返回按检测置信度降序的 [{bbox, quad, det_conf}]（整帧坐标）。
    """
    out: list[dict] = []
    if _get() is None or crop is None or crop.size == 0:
        return out
    h, w = crop.shape[:2]
    if w < MIN_PLATE_W or h < MIN_PLATE_H:
        return out
    min_conf = max(0.05, conf * WEAK_CONF_RATIO)
    bands = _bands_enabled()

    def scan(img, off, size):
        hh, ww = img.shape[:2]
        t0 = time.perf_counter()
        rect = None
        if fd_ctx is not None:
            try:
                rect = (int(round(float(off[0]))), int(round(float(off[1]))), int(ww), int(hh))
            except Exception:
                rect = None
        try:
            box_list, conf_list, cls_list, quads = _detect_boxes(
                img, min_conf, size, fd_ctx=fd_ctx, rect=rect)
        except Exception as exc:
            bump("det_error")
            log.warning("车牌定位失败: %s", exc)
            return
        _timer.add("检测推理", time.perf_counter() - t0)
        for i, (box, score, _cls) in enumerate(zip(box_list, conf_list, cls_list)):
            if float(score) < conf:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(ww, x2), min(hh, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < MIN_PLATE_W or bh < MIN_PLATE_H:
                continue
            quad = None
            if quads is not None:
                q = quads[i]
                quad = [[round(float(q[k][0]) + off[0], 1), round(float(q[k][1]) + off[1], 1)]
                        for k in range(4)]
            out.append({
                "bbox": [x1 + off[0], y1 + off[1], bw, bh],
                "quad": quad,
                "det_conf": round(float(score), 3),
            })

    t_all = time.perf_counter()
    scan(crop, offset, imgsz)
    if not out and not _light_ocr() and bands:
        for top, bottom in SCAN_BANDS:
            y0, y1 = int(h * top), int(h * bottom)
            if y1 - y0 < 40:
                continue
            scan(crop[y0:y1, :], (offset[0], offset[1] + y0), 640)
            if out:
                break
    _timer.add("定位区域", time.perf_counter() - t_all)
    out.sort(key=lambda r: -r["det_conf"])
    _tls.located = bool(out)
    _tls.decoded = False
    return out


def recognize_crop(crop: np.ndarray, offset=(0, 0), conf: float = DETECT_CONF,
                   fd_ctx=None):
    """在车辆区域里找车牌并识别。

    先整车 1280 找一轮（车牌可能在车头/车尾任意高度）；整车完全没定位到
    车牌时，再把车身按高度切成几条带（SCAN_BANDS）分别用 640 扫一遍：
    每条带只占车身一部分，送进网络的等效放大倍数更高，远处小牌更容易检出。
    结果去重后按「是否读出有效车牌 + 置信度」排序。
    fd_ctx 非空时（NV12 fd 零拷贝裁图）车牌定位直接走 RGA fd 裁剪，跳过 BGR 输入。
    """
    _tls.last_weak = []
    _tls.located = False
    _tls.decoded = False
    if _get() is None:
        return []
    bump("event")
    if crop is None or crop.size == 0:
        return []
    h, w = crop.shape[:2]
    if w < MIN_PLATE_W or h < MIN_PLATE_H:
        bump("crop_too_small")
        return []

    found = []
    weak_raw: list[dict] = []
    t0 = time.perf_counter()
    found.extend(_detect_region(crop, offset, conf, DETECT_SIZE, weak_raw, fd_ctx=fd_ctx))
    too_small = any(item.get("_too_small") for item in weak_raw)
    weak_raw = [item for item in weak_raw if not item.get("_too_small")]
    # 轻量化设备上一次车牌检测就要几百毫秒并与整车检测抢核：不再做分带二次扫描
    if not found and h >= 48 and not _light_ocr() and _bands_enabled():
        for top, bottom in SCAN_BANDS:
            y0, y1 = int(h * top), int(h * bottom)
            if y1 - y0 < 40:
                continue
            band = []
            found.extend(
                _detect_region(
                    crop[y0:y1, :], (offset[0], offset[1] + y0), conf, 640, band,
                    fd_ctx=fd_ctx
                )
            )
            too_small = too_small or any(item.get("_too_small") for item in band)
            weak_raw.extend(item for item in band if not item.get("_too_small"))
            if found:
                break
    # 检出过但都小于 MIN_PLATE_W/H 时 found 为空，单独记为「太小」，便于区分
    if found:
        bump("located")
    elif too_small:
        bump("small_skip")
    else:
        bump("no_detect")
    _timer.add("定位区域", time.perf_counter() - t0)
    # 每次识别结束都输出一次本次结果分类 + 累计成功率，日志里可直接看出卡在哪一步
    log_stats()

    # 弱检出统一换算为相对原始 crop 的归一化坐标（与上传小图一致），按 IoU 去重
    ox0, oy0 = float(offset[0]), float(offset[1])
    weak_out: list[dict] = []
    for item in weak_raw:
        bbox = item.get("bbox") or []
        quad = item.get("quad") or []
        if len(bbox) != 4 or len(quad) != 4:
            continue
        bx, by, bw, bh = (float(v) for v in bbox)
        nx = max(0.0, min((bx - ox0) / w, 1.0))
        ny = max(0.0, min((by - oy0) / h, 1.0))
        nw = max(0.0, min(bw / w, 1.0 - nx))
        nh = max(0.0, min(bh / h, 1.0 - ny))
        if nw < 0.002 or nh < 0.002:
            continue
        nq = []
        for p in quad:
            nq.append([
                round(max(0.0, min((float(p[0]) - ox0) / w, 1.0)), 5),
                round(max(0.0, min((float(p[1]) - oy0) / h, 1.0)), 5),
            ])
        weak_out.append({
            "cls": item.get("cls") or "single",
            "bbox": [round(nx, 5), round(ny, 5), round(nw, 5), round(nh, 5)],
            "quad": nq,
            "conf": item.get("conf", 0.0),
        })
    weak_out.sort(key=lambda r: float(r.get("conf") or 0.0), reverse=True)
    weak_dedup: list[dict] = []
    for r in weak_out:
        if any(_iou(r["bbox"], d["bbox"]) > 0.5 for d in weak_dedup):
            continue
        weak_dedup.append(r)
        if len(weak_dedup) >= WEAK_LIMIT:
            break
    _tls.last_weak = weak_dedup

    # 同一块车牌可能被整车/下半区各检出一次，按 IoU 去重
    found.sort(
        key=lambda r: (
            r["ok"],
            _score(r["text"], r["conf"], r.get("color", "")) + r["det_conf"] * 0.5,
        ),
        reverse=True,
    )
    out = []
    for r in found:
        if any(_iou(r["bbox"], d["bbox"]) > 0.4 for d in out):
            continue
        out.append(r)
    _tls.located = bool(out)
    _tls.decoded = any(r.get("ok") for r in out)
    return out
