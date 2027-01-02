# -*- coding: utf-8 -*-
"""YOLO 目标检测封装：车辆、行人、交通标志/路牌。"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from .edge_infer import (
    DEFAULT_COCO_CLASSES,
    DEFAULT_COCO_NAMES,
    backend_plan,
    decode_detect,
    letterbox,
    load_meta,
    open_runner,
    open_runner_path,
    yolo_input,
)
from .rknn_backend import soc_name

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
# 检测权重默认路径（云端下发的新权重也写到这里，热替换后继续使用该路径）
def _meta_input_hw(meta: dict, fallback: int = 640) -> tuple[int, int]:
    """读取模型输入尺寸 (h, w)，兼容方形 imgsz 与矩形 input/input_h/input_w。"""
    inp = meta.get("input")
    if isinstance(inp, (list, tuple)) and len(inp) == 4:
        try:
            h, w = int(inp[2]), int(inp[3])
            if h > 0 and w > 0:
                return h, w
        except (TypeError, ValueError):
            pass
    im = meta.get("imgsz")
    if isinstance(im, (list, tuple)) and len(im) == 2:
        try:
            return int(im[0]), int(im[1])
        except (TypeError, ValueError):
            pass
    h = int(meta.get("input_h") or 0)
    w = int(meta.get("input_w") or 0)
    if h > 0 and w > 0:
        return h, w
    v = int(im or fallback)
    return v, v


DET_WEIGHTS = ROOT / "yolo26s.pt"
# 边缘模型：实际目标平台由云端产物/平台 pin 决定，本地文件名固定为当前生产平台 rk3576
RKNN_DIR = ROOT / "models" / "rknn"
RKNN_WEIGHTS = RKNN_DIR / "yolo26s_640_rk3576.rknn"
ONNX_WEIGHTS = RKNN_DIR / "yolo26s_640.onnx"
META_PATH = RKNN_DIR / "yolo26s_640.meta.json"
# 远景检测（远景 ROI 裁切 / 大模型定期补检）配置：由 relay 在管线启动时读取并下传
FAR_CONFIG_PATH = RKNN_DIR / "far.json"

# COCO 中与交通场景相关的类别
KEEP_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "traffic light", "stop sign",
}

VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}

# 分类型最低置信度：行人误检多，卡得更严；bus/truck 训练样本少、背景纹理误检概率高，也提高门槛
# 优先级：环境变量 > 服务端下发的设备优化模板（device_plan） > 内置默认
def _min_conf_for(cls_name: str, env_name: str, default: float) -> float:
    raw = os.getenv(env_name, "").strip()
    if raw:
        try:
            val = float(raw)
            return val if 0.05 <= val <= 0.95 else default
        except ValueError:
            return default
    try:
        from . import device_plan

        val = device_plan.min_conf_defaults().get(cls_name)
        if val is not None and 0.05 <= float(val) <= 0.95:
            return float(val)
    except Exception:
        pass
    return default


MIN_CONF = {
    "person": _min_conf_for("person", "CCTV_MIN_CONF_PERSON", 0.5),
    "bicycle": _min_conf_for("bicycle", "CCTV_MIN_CONF_BICYCLE", 0.45),
    "bus": _min_conf_for("bus", "CCTV_MIN_CONF_BUS", 0.55),
    "truck": _min_conf_for("truck", "CCTV_MIN_CONF_TRUCK", 0.50),
}

# 难例采集：低于正式阈值但高于该比例的候选框作为弱检出上报
WEAK_CONF_RATIO = 0.5
WEAK_LIMIT = 50

# 慢推理判定：显卡上单帧约 10ms，超过这个值连续出现就认为推理链路退化了
SLOW_MS = 250
SLOW_LIMIT = 10

# 检测框高度上限：只拦明显离谱的误检框（把护栏/树影/路牌一起框进去）。
# 真实车辆在画面上的 h/w：小汽车约 0.5~1.0、公交车/卡车近距最多约 2.5，
# 上限放宽到 3.0 左右，正常车体不会被裁；超过时以底边为锚裁到上限
# （车底/车轮比车顶稳定，裁顶不会让框上移脱开车辆）。
MAX_ASPECT = {"car": 1.3, "bus": 2.6, "truck": 2.8, "motorcycle": 1.5, "bicycle": 1.5}
# 估算车辆框最高不能超过画面高度的这个比例（只拦异常高的远景误检框）
MAX_H_FRAC = 0.75

# 自检参考图（画面内有明确车辆）：用于识别「加载/预热都成功、但输出恒无检出」的坏模型
# （例如服务端 INT8 量化把 bbox 与置信度放进同一张量共用一套量化参数，置信度全部变成 0）
SELFTEST_IMAGE = Path(__file__).resolve().parent / "assets" / "det_selftest.jpg"
SELFTEST_MIN_CONF = 0.4

def _head_classes(output) -> int:
    """从一次真实推理输出推断类别数：单输出 = 通道数-4，head6 = cls 输出通道数。"""
    if isinstance(output, (list, tuple)):
        if len(output) == 6:
            cls_arr = np.asarray(output[3])
            return int(cls_arr.shape[1]) if cls_arr.ndim == 4 else 0
        if not output:
            return 0
        output = output[0]
    arr = np.asarray(output)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        return 0
    return int(min(arr.shape)) - 4


def _resolve_head_meta(output, meta_classes: int, meta_names: dict) -> tuple[int, dict]:
    """用一次真实推理的输出形状校对类别数。

    服务端产物与 meta 可能对不上（例如 meta 写 9 类交通模型，实际权重仍是 80 类 COCO，
    输出 (84, 8400)）；只按 meta 的类别数解码会直接抛「YOLO 输出形状不匹配」，检测全挂。
    这里以模型实际输出类别数（单输出通道数 4+K / head6 cls 通道数 K）为准，
    类别名不配套时回退默认 COCO 映射。
    """
    try:
        real = _head_classes(output)
        if real <= 0 or real > 512:
            return meta_classes, meta_names
        if real == meta_classes:
            return meta_classes, meta_names
        if real == DEFAULT_COCO_CLASSES:
            fixed = dict(DEFAULT_COCO_NAMES)
        elif len(meta_names) == real:
            fixed = meta_names
        else:
            fixed = {i: str(i) for i in range(real)}
        log.warning("检测模型实际输出 %d 类，与 meta 标注的 %d 类不一致，按实际输出解码",
                    real, meta_classes)
        return real, fixed
    except Exception:
        return meta_classes, meta_names


CN_NAMES = {
    "person": "行人",
    "bicycle": "自行车",
    "car": "小汽车",
    "motorcycle": "摩托车",
    "bus": "公交车",
    "truck": "卡车",
    "traffic light": "红绿灯",
    "stop sign": "停车标志",
    "road_sign": "路牌",
}


def _file_sha256(path: Path) -> str:
    """整文件 sha256：模型没有版本号，用内容哈希作唯一指纹（流式读，避免整包进内存）。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Detector:
    """包装 Ultralytics YOLO。优先使用独显，若 models/sign.pt 存在会额外用于路牌检测。"""

    def __init__(self, weights: str = "yolo26s.pt"):
        self.last_weak: list[dict] = []
        # 同一个模型对象不能被多个线程同时 predict（会互相等内部初始化而卡死），
        # 用实例锁保护；不同模型实例之间互不影响。
        self._infer_lock = threading.Lock()
        self._slow_hits = 0
        self._last_recover = 0.0
        self._edge = None
        self._edge_kind = ""
        self._edge_names: dict[int, str] = {}
        self._edge_num_classes = DEFAULT_COCO_CLASSES
        self.model = None
        self.model_path = None
        self.weight_sha = ""
        # 最近一次边缘模型加载/热更新失败的原因（供云端同步把真实原因回显到页面）
        self.last_error = ""
        # 最近一次检测的诊断数据：推理耗时(ms) / 模型原始输出框数 / 过滤后框数
        self.last_infer_ms = 0.0
        self.last_pred_count = 0
        self.last_keep_count = 0
        # 远景检测（远景 ROI 裁切 / 大模型定期补检）：未配置时为 None，不影响主检测
        self._far: dict | None = None
        self.far_error = ""
        self.last_far_ms = 0.0
        self.last_far_count = 0
        self.far_passes = 0
        self.sign_model = None
        self.device = "cpu"
        self.half = False
        self.imgsz = 640
        self.input_hw = (640, 640)  # 边缘模型输入 (h, w)：支持 16:9 矩形输入
        self.device_label = "CPU"
        if self._init_edge():
            try:
                self._warmup_edge()
            except Exception as exc:
                # RKNN 模型预热失败（不可用）：先尝试 ONNX 回退模型，没有可用的再抛出
                if not self._fallback_onnx(f"RKNN 检测模型预热失败: {exc}"):
                    raise
            else:
                self._maybe_fallback_onnx()
            return
        # 边缘环境（RKNN/ONNX）模型文件未到位时不要直接抛 "No module named 'torch'"：
        # 板端精简安装本来就没有 torch，报 torch 缺失会误导排查，这里给出明确的“等待模型下发”提示
        try:
            self._init_torch(weights)
        except ModuleNotFoundError as exc:
            if exc.name in ("torch", "ultralytics"):
                raise RuntimeError(
                    "检测模型尚未就绪：models/rknn/ 下缺少本机可用的模型文件，且未安装 "
                    f"{exc.name}；请确认云端模型服务器已发布对应平台产物，待模型自动下发完成后再开始分析"
                ) from exc
            raise

    def _init_edge(self) -> bool:
        """优先使用 RKNN/ONNX 边缘模型（RK3568 板端必须有；本机可用 CCTV_BACKEND=ort 验证）。"""
        kind = backend_plan(RKNN_WEIGHTS, ONNX_WEIGHTS, force_env="CCTV_DET_BACKEND")
        if not kind:
            return False
        runner, kind = open_runner(RKNN_WEIGHTS, ONNX_WEIGHTS, label="整车检测", force_env="CCTV_DET_BACKEND")
        if runner is None:
            raise RuntimeError(
                "边缘检测模型加载失败：检查 models/rknn/ 下的 .rknn/.onnx 与板端 rknnlite 运行时"
            )
        meta = load_meta(META_PATH)
        names = meta.get("names") or dict(DEFAULT_COCO_NAMES)
        self._edge = runner
        self._edge_kind = kind
        self._edge_names = names
        self._edge_num_classes = int(meta.get("num_classes") or max(DEFAULT_COCO_CLASSES, len(names)))
        self.input_hw = _meta_input_hw(meta, 640)
        self.imgsz = max(self.input_hw)
        self.model_path = Path(runner.path)
        self.weight_sha = _file_sha256(self.model_path)[:12]
        self.device = "npu" if kind == "rknn" else "cpu"
        if kind == "rknn":
            soc = soc_name()
            self.device_label = "NPU · " + (soc.upper() if soc else "RK3568")
        else:
            self.device_label = "ONNX · CPU"
        log.info("整车检测模型: %s（sha %s，%s，input=%dx%d）",
                 self.model_path.name, self.weight_sha, self.device_label,
                 self.input_hw[1], self.input_hw[0])
        return True

    def _warmup_edge(self):
        """预热一次边缘推理，确认模型和 NPU 运行时可用并记录首帧耗时。

        预热失败说明该模型在当前 NPU 运行时上跑不起来（如输入布局不对/模型不兼容），
        直接抛错让上层走失败/回滚流程，不要带着坏模型继续初始化。
        """
        blank = np.zeros((self.input_hw[0], self.input_hw[1], 3), dtype=np.uint8)
        try:
            with self._infer_lock:
                t0 = time.perf_counter()
                out = self._edge.infer(yolo_input(blank, self._edge_kind))
                cost = (time.perf_counter() - t0) * 1000
            if out:
                self._edge_num_classes, self._edge_names = _resolve_head_meta(
                    out, self._edge_num_classes, self._edge_names)
            log.info("检测模型预热完成（%s，首帧 %.0fms，%d 类）",
                     self.device_label, cost, self._edge_num_classes)
        except Exception as exc:
            self.last_error = f"边缘检测模型预热失败: {exc}"
            log.warning("检测模型预热失败（%s）: %s", self.device_label, exc)
            try:
                self._edge.release()
            except Exception:
                pass
            self._edge = None
            raise RuntimeError(self.last_error) from exc

    def _selftest_runner(self, runner, kind: str, num_classes: int,
                         names: dict, input_hw: tuple[int, int] | None = None
                         ) -> tuple[bool, int, dict]:
        """用内置参考图验证模型是否真能检出目标（加载成功 ≠ 能检出）。

        服务端 INT8 量化可能把输出置信度压成 0：不报错、预热通过，但每帧 0 个框。
        input_hw 为新模型输入尺寸 (h, w)（热更新时 self.input_hw 尚未切过去，必须用新尺寸自检）。
        返回 (是否检出参考图中的目标, 校正后的类别数, 类别名)；参考图缺失时不拦截。
        """
        try:
            import cv2
            im = cv2.imread(str(SELFTEST_IMAGE))
            if im is None:
                return True, num_classes, names
            lb, ratio, pad = letterbox(im, input_hw or self.input_hw)
            outs = runner.infer(yolo_input(lb, kind))
            if not outs:
                return False, num_classes, names
            num_classes, names = _resolve_head_meta(outs, num_classes, names)
            preds = decode_detect(outs, ratio, pad, conf=SELFTEST_MIN_CONF, iou=0.7,
                                  num_classes=num_classes)
            hit = any(names.get(cid, str(cid)) in KEEP_CLASSES for cid, _s, _b in preds)
            return hit, num_classes, names
        except Exception as exc:
            log.warning("检测模型自检异常: %s", exc)
            return False, num_classes, names

    def _maybe_fallback_onnx(self):
        """RKNN 模型通过预热但自检不通过（如服务端 INT8 量化异常）时，回退 ONNX 模型。"""
        if self._edge is None or self._edge_kind != "rknn":
            return
        hit, num_classes, names = self._selftest_runner(
            self._edge, self._edge_kind, self._edge_num_classes, self._edge_names)
        if hit:
            self._edge_num_classes, self._edge_names = num_classes, names
            return
        log.warning("RKNN 检测模型自检未通过（参考图里的车辆未检出，疑似模型量化/导出异常）")
        self._fallback_onnx("RKNN 检测模型自检未通过")

    def _fallback_onnx(self, reason: str) -> bool:
        """回退到 ONNX 检测模型（onnxruntime CPU 推理），RKNN 模型不可用/坏掉时使用。"""
        log.warning("%s，尝试回退 ONNX 检测模型", reason)
        runner = None
        try:
            if not ONNX_WEIGHTS.exists():
                from . import cloud_sync
                if not cloud_sync.fetch_det_onnx(ONNX_WEIGHTS):
                    log.warning("ONNX 检测模型下载失败，回退失败")
                    return False
            runner, kind = open_runner_path(ONNX_WEIGHTS, label="整车检测")
            if runner is None:
                return False
            meta = load_meta(META_PATH)
            names = meta.get("names") or self._edge_names
            num_classes = int(meta.get("num_classes") or self._edge_num_classes)
            input_hw = _meta_input_hw(meta, self.imgsz)
            imgsz = max(input_hw)
            blank = np.zeros((input_hw[0], input_hw[1], 3), dtype=np.uint8)
            out = runner.infer(yolo_input(blank, kind))
            if out:
                num_classes, names = _resolve_head_meta(out, num_classes, names)
            hit, num_classes, names = self._selftest_runner(
                runner, kind, num_classes, names, input_hw=input_hw)
            if not hit:
                log.warning("ONNX 检测模型自检也未通过，放弃回退")
                try:
                    runner.release()
                except Exception:
                    pass
                return False
            old = self._edge
            self._edge = runner
            self._edge_kind = kind
            self._edge_names = names
            self._edge_num_classes = num_classes
            self.imgsz = imgsz
            self.input_hw = input_hw
            self.model_path = ONNX_WEIGHTS
            self.weight_sha = _file_sha256(ONNX_WEIGHTS)[:12]
            self.device = "cpu"
            self.device_label = "ONNX · CPU（RKNN 模型异常回退）"
            if old is not None and old is not runner:
                try:
                    old.release()
                except Exception:
                    pass
            self.last_error = ""
            log.warning("检测已切到 ONNX 回退模型：%s（sha %s，CPU 推理，帧率会明显低于 NPU）",
                        ONNX_WEIGHTS.name, self.weight_sha)
            return True
        except Exception as exc:
            log.warning("ONNX 检测模型回退失败: %s", exc)
            if runner is not None:
                try:
                    runner.release()
                except Exception:
                    pass
            return False

    def _init_torch(self, weights: str):
        """原有桌面 GPU 路径：PyTorch + Ultralytics。"""
        import torch
        from ultralytics import YOLO

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.half = self.device != "cpu"
        # 有显卡时用更高推理分辨率，兼顾远处目标与画质
        self.imgsz = 960 if self.device != "cpu" else 640
        try:
            # Web 页面手动固定过检测输入尺寸时，重启后沿用该尺寸
            from . import det_input
            saved = det_input.pinned_imgsz()
            if saved:
                self.imgsz = saved
        except Exception:
            pass
        self.input_hw = (self.imgsz, self.imgsz)
        if self.device != "cpu":
            self.device_label = f"GPU · {torch.cuda.get_device_name(0)}"
        else:
            self.device_label = "CPU"
        log.info("推理设备: %s, imgsz=%d", self.device_label, self.imgsz)

        weight_path = Path(weights)
        if not weight_path.exists():
            # 进程工作目录可能不在项目根目录，再到项目根目录找一次
            root_path = ROOT / weights
            if root_path.exists():
                weight_path = root_path
        if not weight_path.exists() and weights == "yolo26s.pt":
            fallback = Path("yolov8n.pt")
            if not fallback.exists():
                fallback = ROOT / "yolov8n.pt"
            if fallback.exists():
                log.warning("未找到 %s，回退使用 %s", weights, fallback)
                weight_path = fallback
        self.model = YOLO(str(weight_path))
        self.model_path = weight_path
        # 权重指纹（sha256 前 12 位）：权重文件本身没有可靠的版本号，
        # 用内容哈希当「版本」才能说清当前跑的是哪一份
        self.weight_sha = _file_sha256(weight_path)[:12]
        log.info("整车检测模型: %s（sha %s）", weight_path.name, self.weight_sha)
        sign_path = Path("models/sign.pt")
        if sign_path.exists():
            self.sign_model = YOLO(str(sign_path))
            log.info("已加载自定义路牌模型: %s", sign_path)
        self._warmup()

    def _warmup(self, model=None):
        """跑一次空推理完成预热，并确认模型真的跑在显卡上。

        Ultralytics 首次 predict 会懒加载 torchvision、编译 CUDA kernel，
        在 Windows 上首帧可能阻塞几十秒；放在初始化阶段做完，避免检测线程
        第一帧就卡住、画面长时间没有框。

        个别情况下 CUDA 会初始化失败并静默退回 CPU：每帧要几百毫秒，检测
        帧率掉到个位数，表现就是框完全跟不上画面。这里检查推理设备，必要时
        重建推理器重试一次。
        """
        model = model or self.model
        kwargs = {"imgsz": self.imgsz, "device": self.device, "verbose": False}
        if self.half:
            kwargs["quantize"] = 16
        blank = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            with self._infer_lock:
                t0 = time.perf_counter()
                model.predict(blank, **kwargs)
                cost = (time.perf_counter() - t0) * 1000
                dev = getattr(getattr(model, "predictor", None), "device", None)
                if self.device != "cpu" and getattr(dev, "type", "") != "cuda":
                    log.warning("检测模型没跑在显卡上（%s），重建推理器重试", dev)
                    model.predictor = None
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    t0 = time.perf_counter()
                    model.predict(blank, **kwargs)
                    cost = (time.perf_counter() - t0) * 1000
                    dev = getattr(getattr(model, "predictor", None), "device", None)
            log.info("检测模型预热完成（推理设备 %s，首帧 %.0fms）", dev, cost)
        except Exception as exc:
            log.warning("检测模型预热失败: %s", exc)

    def reload_model(self, weights_path: str | Path) -> bool:
        """热替换主检测模型：新权重加载并预热成功后原子切换，失败保留旧模型。"""
        if self._edge is not None:
            return self._reload_edge(Path(weights_path))
        path = Path(weights_path)
        if not path.exists():
            log.warning("检测模型文件不存在: %s", path)
            return False
        try:
            from ultralytics import YOLO
            new_model = YOLO(str(path))
        except Exception as exc:
            log.warning("检测模型加载失败: %s", exc)
            return False
        self._warmup(new_model)
        with self._infer_lock:
            self.model = new_model
            self.model_path = path
            self.weight_sha = _file_sha256(path)[:12]
        log.info("检测模型已热替换: %s（sha %s）", path.name, self.weight_sha)
        return True

    def _reload_edge(self, path: Path) -> bool:
        """边缘后端热替换：按后缀重载 .rknn/.onnx 并预热，成功后原子切换 runner。"""
        if not path.exists():
            self.last_error = f"模型文件不存在: {path.name}"
            log.warning("检测模型文件不存在: %s", path)
            return False
        try:
            same = (self.model_path is not None
                    and Path(self.model_path).resolve() == path.resolve())
            if same and self.weight_sha and self.weight_sha == _file_sha256(path)[:12]:
                log.info("检测模型文件未变化，跳过重复加载: %s", path.name)
                return True
        except OSError:
            pass
        runner = None
        try:
            runner, kind = open_runner_path(path, label="整车检测")
            meta = load_meta(META_PATH)
            names = meta.get("names") or self._edge_names
            num_classes = int(meta.get("num_classes") or max(DEFAULT_COCO_CLASSES, len(names)))
            input_hw = _meta_input_hw(meta, self.imgsz)
            imgsz = max(input_hw)
            blank = np.zeros((input_hw[0], input_hw[1], 3), dtype=np.uint8)
            t0 = time.perf_counter()
            out = runner.infer(yolo_input(blank, kind))
            cost = (time.perf_counter() - t0) * 1000
            if out:
                num_classes, names = _resolve_head_meta(out, num_classes, names)
            hit, num_classes, names = self._selftest_runner(
                runner, kind, num_classes, names, input_hw=input_hw)
            if not hit:
                raise RuntimeError("新检测模型自检未通过：参考图中的车辆未检出（疑似模型量化/导出异常）")
        except Exception as exc:
            self.last_error = f"边缘检测模型加载/预热失败: {exc}"
            log.warning("边缘检测模型热更新失败，保留旧模型: %s", exc)
            if runner is not None:
                try:
                    runner.release()
                except Exception:
                    pass
            return False
        with self._infer_lock:
            old = self._edge
            self._edge = runner
            self._edge_kind = kind
            self._edge_names = names
            self._edge_num_classes = num_classes
            self.imgsz = imgsz
            self.input_hw = input_hw
            self.model_path = path
            self.weight_sha = _file_sha256(path)[:12]
            # 之前可能因模型异常回退到 ONNX（device_label 是 ONNX），热更新成功后要恢复设备标识
            if kind == "rknn":
                soc = soc_name()
                self.device = "npu"
                self.device_label = "NPU · " + (soc.upper() if soc else "RK3568")
            else:
                self.device = "cpu"
                self.device_label = "ONNX · CPU"
        if old is not None:
            try:
                old.release()
            except Exception:
                pass
        self.last_error = ""
        log.info("检测模型已热替换（%s）: %s（sha %s，首帧 %.0fms）",
                 self.device_label, path.name, self.weight_sha, cost)
        return True

    def _predict(self, model, frame, conf: float):
        kwargs = {
            "conf": conf,
            "imgsz": self.imgsz,
            "device": self.device,
            "verbose": False,
        }
        if self.half:
            kwargs["quantize"] = 16  # 显卡上用 FP16 推理
        with self._infer_lock:
            t0 = time.perf_counter()
            result = model.predict(frame, **kwargs)[0]
        self._watch_latency(model, (time.perf_counter() - t0) * 1000)
        return result

    def _watch_latency(self, model, cost_ms: float) -> None:
        """慢推理告警。

        有显卡时单帧只要 10ms 左右，变成几百毫秒就说明推理链路出问题了：
        检测帧率会掉到个位数，画面上的框完全跟不上。这里只做限频告警，
        重建模型解决不了问题（同进程里重建仍慢，只有重启进程才恢复）。
        """
        if self.device == "cpu" or cost_ms < SLOW_MS:
            self._slow_hits = 0
            return
        self._slow_hits += 1
        if self._slow_hits < SLOW_LIMIT:
            return
        self._slow_hits = 0
        now = time.time()
        if now - self._last_recover < 60:
            return
        self._last_recover = now
        dev = getattr(getattr(model, "predictor", None), "device", None)
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
        except Exception:
            cuda_ok = False
        log.warning("检测推理异常缓慢（%.0fms/帧，推理设备 %s，cuda 可用 %s，线程数 %d）",
                    cost_ms, dev, cuda_ok, threading.active_count())

    def detect(self, frame, conf: float = 0.35, weak_out: list | None = None) -> list[dict]:
        """检测一帧。weak_out 非空时弱检出写入该列表而不覆盖共享的 last_weak，
        供后台线程（如高清样本重检）并发调用，避免干扰主检测线程读取 last_weak。"""
        if self._edge is not None:
            return self._detect_edge(frame, conf, weak_out=weak_out)
        return self._detect_torch(frame, conf, weak_out=weak_out)

    def _detect_edge(self, frame, conf: float, weak_out: list | None = None) -> list[dict]:
        """RKNN/ONNX 边缘推理：letterbox → 推理 → 解码/NMS，输出格式与原 PyTorch 路径一致。"""
        h, w = frame.shape[:2]
        min_conf = max(0.05, conf * WEAK_CONF_RATIO)
        lb, ratio, pad = letterbox(frame, self.input_hw)
        inp = yolo_input(lb, self._edge_kind)
        with self._infer_lock:
            t0 = time.perf_counter()
            outs = self._edge.infer(inp)
            cost_ms = (time.perf_counter() - t0) * 1000
        self._watch_edge_latency(cost_ms)
        try:
            preds = decode_detect(
                outs, ratio, pad, conf=min_conf, iou=0.7,
                num_classes=self._edge_num_classes,
            )
        except ValueError:
            # 运行中模型输出类别数与 meta 不一致：按实际输出自动纠正后重解一次
            classes, names = _resolve_head_meta(outs, self._edge_num_classes, self._edge_names)
            if classes == self._edge_num_classes:
                raise
            self._edge_num_classes, self._edge_names = classes, names
            preds = decode_detect(
                outs, ratio, pad, conf=min_conf, iou=0.7,
                num_classes=self._edge_num_classes,
            )
        return self.format_edge_preds(preds, w, h, conf, cost_ms=cost_ms, weak_out=weak_out)

    def format_edge_preds(self, preds, w: int, h: int, conf: float,
                          cost_ms: float | None = None, weak_out: list | None = None) -> list[dict]:
        """把 (cls_id, score, xyxy) 序列过滤成项目统一的检测框结构。

        原生零拷贝 C++ 后处理路径与 RKNNLite 路径共用：按类别最低置信度过滤、
        弱检出留给难例上报、车辆框做高度约束与去重。
        """
        if cost_ms is not None:
            self._watch_edge_latency(float(cost_ms))
            self.last_infer_ms = round(float(cost_ms), 1)
        out: list[dict] = []
        weak: list[dict] = []
        for cls_id, score, box in preds:
            name = self._edge_names.get(cls_id, str(cls_id))
            if name not in KEEP_CLASSES:
                continue
            x1, y1, x2, y2 = box
            if score < MIN_CONF.get(name, conf):
                if len(weak) < WEAK_LIMIT and w > 0 and h > 0:
                    weak.append({
                        "cls": name,
                        "conf": round(score, 4),
                        "bbox": [round(x1 / w, 5), round(y1 / h, 5),
                                 round((x2 - x1) / w, 5), round((y2 - y1) / h, 5)],
                    })
                continue
            out.append({
                "cls": name,
                "label": CN_NAMES.get(name, name),
                "conf": round(score, 4),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "source": "coco",
            })
        if weak_out is not None:
            weak_out.extend(weak)
        else:
            self.last_weak = weak
        self.last_pred_count = len(preds)
        out = _cap_vehicle_boxes(_dedupe(out), w, h)
        self.last_keep_count = len(out)
        return out

    def _watch_edge_latency(self, cost_ms: float) -> None:
        if cost_ms < SLOW_MS:
            self._slow_hits = 0
            return
        self._slow_hits += 1
        if self._slow_hits < SLOW_LIMIT:
            return
        self._slow_hits = 0
        now = time.time()
        if now - self._last_recover < 60:
            return
        self._last_recover = now
        log.warning("边缘检测推理缓慢（%.0fms/帧，%s，imgsz=%d）",
                    cost_ms, self.device_label, self.imgsz)

    # ---------- 远景检测（远景 ROI 裁切 / 大模型定期补检） ----------
    def set_far_config(self, cfg: dict | None) -> bool:
        """配置或热切换远景检测模型（mode=roi/full；None/off 关闭），失败保留原状。

        cfg: {"mode": "roi"|"full", "path": 模型绝对路径, "imgsz": int,
              "roi": [cx, cy, w, h]（归一化，mode=roi 时生效）, "interval": 秒}
        主检测模型热更新不受影响（远景检测是独立 runner，单独加载）。
        """
        mode = str((cfg or {}).get("mode") or "").strip().lower()
        if not cfg or mode not in ("roi", "full"):
            self._release_far()
            return False
        try:
            path = Path(str(cfg.get("path") or ""))
            imgsz = int(cfg.get("imgsz") or 640)
            roi = [float(v) for v in (cfg.get("roi") or [0.5, 0.55, 0.5, 0.5])]
            if len(roi) != 4:
                roi = [0.5, 0.55, 0.5, 0.5]
            interval = float(cfg.get("interval") or 1.0)
        except Exception as exc:
            self.far_error = f"远景检测配置无效: {exc}"
            log.warning(self.far_error)
            return False
        cur = self._far
        if (cur is not None and cur.get("path") == path and cur.get("imgsz") == imgsz
                and cur.get("mode") == mode and cur.get("roi") == roi
                and cur.get("interval") == interval):
            return True
        if not path.is_file():
            self.far_error = f"远景检测模型不存在: {path}"
            log.warning(self.far_error)
            self._release_far()
            return False
        runner = None
        try:
            runner, kind = open_runner_path(path, label="远景检测")
            names = dict(DEFAULT_COCO_NAMES)
            num_classes = DEFAULT_COCO_CLASSES
            blank = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
            t0 = time.perf_counter()
            out = runner.infer(yolo_input(blank, kind))
            cost = (time.perf_counter() - t0) * 1000
            if out:
                num_classes, names = _resolve_head_meta(out, num_classes, names)
        except Exception as exc:
            self.far_error = f"远景检测模型加载失败: {exc}"
            log.warning("远景检测模型加载失败（%s）: %s", path.name, exc)
            if runner is not None:
                try:
                    runner.release()
                except Exception:
                    pass
            self._release_far()
            return False
        old = self._far
        self._far = {
            "mode": mode, "path": path, "runner": runner, "kind": kind,
            "imgsz": imgsz, "names": names, "num_classes": num_classes,
            "roi": roi, "interval": max(0.01, interval),
            "sha": _file_sha256(path)[:12],
        }
        if old is not None:
            try:
                old["runner"].release()
            except Exception:
                pass
        self.far_error = ""
        log.info("远景检测模型已加载（%s）: %s（mode=%s imgsz=%d roi=%s，首帧 %.0fms）",
                 kind, path.name, mode, imgsz, roi, cost)
        return True

    def _release_far(self) -> None:
        old, self._far = self._far, None
        if old is not None:
            try:
                old["runner"].release()
            except Exception:
                pass

    def far_info(self) -> dict:
        """远景检测诊断信息（/api/status 暴露）。"""
        far = self._far
        if far is None:
            return {"far_mode": "", "far_model": "", "far_imgsz": 0,
                    "far_ms": 0.0, "far_count": 0, "far_passes": 0, "far_error": self.far_error}
        return {
            "far_mode": far["mode"],
            "far_model": Path(far["path"]).name,
            "far_imgsz": int(far["imgsz"]),
            "far_ms": round(float(self.last_far_ms), 1),
            "far_count": int(self.last_far_count),
            "far_passes": int(self.far_passes),
            "far_error": self.far_error,
        }

    def detect_far(self, crop: np.ndarray, offset: tuple[int, int] = (0, 0),
                   conf: float = 0.35, edge_guard: bool = False) -> list[dict]:
        """在远景裁图（或整帧）上跑独立模型，返回换算回源帧坐标的检测框。

        edge_guard=True（ROI 裁切）时丢掉贴着裁切边界的框（被 ROI 边界截断的半个
        车身），避免把截断框当完整车辆建轨。
        """
        far = self._far
        if far is None or crop is None or getattr(crop, "size", 0) == 0:
            return []
        h, w = crop.shape[:2]
        if h < 8 or w < 8:
            return []
        runner = far["runner"]
        min_conf = max(0.05, conf * WEAK_CONF_RATIO)
        lb, ratio, pad = letterbox(crop, far["imgsz"])
        inp = yolo_input(lb, far["kind"])
        with self._infer_lock:
            t0 = time.perf_counter()
            outs = runner.infer(inp)
            cost_ms = (time.perf_counter() - t0) * 1000
        try:
            preds = decode_detect(outs, ratio, pad, conf=min_conf, iou=0.7,
                                  num_classes=far["num_classes"])
        except Exception:
            preds = []
        ox, oy = int(offset[0]), int(offset[1])
        out: list[dict] = []
        for cls_id, score, box in preds:
            name = far["names"].get(cls_id, str(cls_id))
            if name not in KEEP_CLASSES:
                continue
            if score < MIN_CONF.get(name, conf):
                continue
            x1, y1, x2, y2 = box
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            if edge_guard and (x1 <= 1.5 or y1 <= 1.5 or x2 >= w - 1.5 or y2 >= h - 1.5):
                continue
            out.append({
                "cls": name,
                "label": CN_NAMES.get(name, name),
                "conf": round(score, 4),
                "bbox": [x1 + ox, y1 + oy, x2 - x1, y2 - y1],
                "source": "far",
            })
        # ROI 裁切后同一辆车会出多个重叠框（NMS 阈值偏松），按主检测同样的规则合并
        out = _dedupe(out)
        self.last_far_ms = round(float(cost_ms), 1)
        self.last_far_count = len(out)
        self.far_passes += 1
        return out

    def _detect_torch(self, frame, conf: float, weak_out: list | None = None) -> list[dict]:
        # 推理阈值压低到正式阈值的一半，把边界弱检出留给难例上报
        model = self.model
        results = self._predict(model, frame, max(0.05, conf * WEAK_CONF_RATIO))
        names = results.names
        out: list[dict] = []
        weak: list[dict] = []
        h, w = frame.shape[:2]

        for box in results.boxes:
            name = names[int(box.cls[0])]
            if name not in KEEP_CLASSES:
                continue
            score = float(box.conf[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            if score < MIN_CONF.get(name, conf):
                if len(weak) < WEAK_LIMIT and w > 0 and h > 0:
                    weak.append({
                        "cls": name,
                        "conf": round(score, 4),
                        "bbox": [round(x1 / w, 5), round(y1 / h, 5),
                                 round((x2 - x1) / w, 5), round((y2 - y1) / h, 5)],
                    })
                continue
            out.append({
                "cls": name,
                "label": CN_NAMES.get(name, name),
                "conf": round(score, 4),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "source": "coco",
            })

        if self.sign_model is not None:
            r2 = self._predict(self.sign_model, frame, conf)
            for box in r2.boxes:
                name = r2.names[int(box.cls[0])]
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                out.append({
                    "cls": "road_sign",
                    "label": CN_NAMES.get(name, str(name)),
                    "conf": round(float(box.conf[0]), 4),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "source": "sign",
                })

        if weak_out is not None:
            weak_out.extend(weak)
        else:
            self.last_weak = weak
        return _cap_vehicle_boxes(_dedupe(out), w, h)


def _cap_vehicle_box(bbox, cls: str, frame_w: int, frame_h: int) -> list[float]:
    """车辆框高度约束：超出正常宽高比/画面比例的框以底边为锚向上裁短。"""
    if cls not in MAX_ASPECT or frame_w <= 0 or frame_h <= 0:
        return bbox
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return bbox
    limit = min(MAX_ASPECT[cls] * w, MAX_H_FRAC * frame_h)
    if h <= limit:
        return bbox
    bottom = y + h
    return [x, bottom - limit, w, limit]


def _cap_vehicle_boxes(items: list[dict], frame_w: int, frame_h: int) -> list[dict]:
    for item in items:
        item["bbox"] = _cap_vehicle_box(item["bbox"], item.get("cls"), frame_w, frame_h)
    return items


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _containment(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller > 0 else 0.0


def _dedupe(items: list[dict]) -> list[dict]:
    """合并同一辆车的重复框（含跨类别：卡车/小汽车），保留置信度更高的。"""
    kept: list[dict] = []
    for item in sorted(items, key=lambda d: -d["conf"]):
        duplicate = False
        for other in kept:
            same_group = item["cls"] == other["cls"]
            both_vehicle = item["cls"] in VEHICLE_CLASSES and other["cls"] in VEHICLE_CLASSES
            if not (same_group or both_vehicle):
                continue
            # 车辆（远处/遮挡时模型常给同一辆车输出两个略偏的框，实测 IoU≈0.35~0.45、
            # 包含度≈0.5~0.65；NMS 0.7 与旧的宽松阈值都拦不住）用更严格的合并阈值，
            # 避免同一辆车被跟踪成多条轨迹、画面叠出多个框
            iou_thr, contain_thr = (0.30, 0.50) if both_vehicle else (0.55, 0.75)
            if both_vehicle:
                # 同尺度车辆（尺寸比接近 1）是同一辆车的重复框概率最高，
                # 实测密集车流里漏网的重复框 IoU≈0.13~0.22、包含度≈0.27~0.44
                ia, ib = item["bbox"], other["bbox"]
                wr = min(ia[2], ib[2]) / max(ia[2], ib[2], 1.0)
                hr = min(ia[3], ib[3]) / max(ia[3], ib[3], 1.0)
                if wr >= 0.6 and hr >= 0.5:
                    iou_thr, contain_thr = 0.20, 0.40
            if _iou(item["bbox"], other["bbox"]) >= iou_thr \
                    or _containment(item["bbox"], other["bbox"]) >= contain_thr:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept
