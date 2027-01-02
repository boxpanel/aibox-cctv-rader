# -*- coding: utf-8 -*-
"""边缘设备（RK3568 等）推理统一入口：RKNN 优先，ONNXRuntime 兜底。

后端选择规则（backend_plan）：
- 环境变量 CCTV_BACKEND=ort|onnx|cpu：强制 ONNXRuntime（开发机验证 RKNN 后处理用）
- 环境变量 CCTV_BACKEND=rknn|npu：强制 RKNN，不可用时回退 ONNX
- CCTV_DET_BACKEND / CCTV_PLATE_BACKEND 可分别覆盖主检测 / 车牌模型
- 未设置（auto）：
    * 装了 rknnlite 且 .rknn 存在 → RKNN；.rknn 缺失但 .onnx 存在 → ONNX
    * 没装 rknnlite（或本机没有可用 PyTorch+CUDA）且 .onnx 存在 → ONNX 兜底
    * 开发机（PyTorch + CUDA 可用）保持原有 PyTorch 路径，不被悄悄降级到 640 ONNX

输入约定：
- YOLO 系：letterbox 后的 BGR 图 → RGB；RKNN 输入 uint8 HWC（转换时写入 /255），
  ONNX 输入 float32 NCHW（/255）
- 车牌 CRNN：BGR 裁图 resize 到 168×48；RKNN 输入 uint8 HWC（转换时写入
  (x/255 - 0.588)/0.193），ONNX 输入 float32 NCHW（同样归一化）
"""
from __future__ import annotations

import json
import logging
import os
import platform as _platform
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import rknn_backend

log = logging.getLogger(__name__)

# COCO 中与交通相关的类别（meta 缺失时的兜底，顺序与 Ultralytics 标准模型一致）
DEFAULT_COCO_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus",
    7: "truck", 9: "traffic light", 11: "stop sign",
}
DEFAULT_COCO_CLASSES = 80


@lru_cache(maxsize=1)
def _ort_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _torch_usable() -> bool:
    """本机是否装了 PyTorch + Ultralytics（原路径可用）。"""
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _torch_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _force_name(force_env: str) -> str:
    return (os.environ.get(force_env) or os.environ.get("CCTV_BACKEND") or "auto").strip().lower()


def arch_name() -> str:
    """CPU 架构名（x86_64 / arm64 / armv7 ...），非瑞芯微设备用它在云端区分产物。"""
    m = _platform.machine().lower()
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    if m in ("aarch64", "arm64", "armv8", "armv8l"):
        return "arm64"
    if m.startswith("armv7"):
        return "armv7"
    return m or "unknown"


def platform_name() -> str:
    """当前设备的模型平台标识（rk3568 / rk3588 / x86_64 / arm64 ...），云端按它下发对应产物。

    优先取 CCTV_PLATFORM，其次读设备树识别瑞芯微芯片，最后退回 CPU 架构名。
    """
    env = (os.environ.get("CCTV_PLATFORM") or "").strip().lower()
    if env:
        return env
    soc = rknn_backend.soc_name()
    if soc:
        return soc
    return arch_name()


def runtime_backend(force_env: str = "") -> str:
    """自动判断当前设备实际应使用的模型后端：'rknn' | 'onnx' | 'torch'。

    规则：
    - 有 rknnlite（瑞芯微 NPU 板端）→ rknn
    - 有 PyTorch + CUDA（桌面 GPU 工作站）→ torch
    - 没有可用 GPU 但有 onnxruntime → onnx（CPU/Linux 服务器等）
    - 其余退回 torch
    环境变量 CCTV_BACKEND / CCTV_DET_BACKEND / CCTV_PLATE_BACKEND 可覆盖：
    rknn|npu / ort|onnx|cpu / torch|pt
    """
    force = _force_name(force_env)
    if force in ("ort", "onnx", "cpu"):
        return "onnx" if _ort_available() else "torch"
    if force in ("rknn", "npu"):
        if rknn_backend.available():
            return "rknn"
        return "onnx" if _ort_available() else "torch"
    if force in ("torch", "pt"):
        return "torch"
    if rknn_backend.available():
        return "rknn"
    if _torch_usable() and _torch_cuda():
        return "torch"
    if _ort_available():
        return "onnx"
    return "torch"


def backend_env(force_env: str = "") -> str:
    """与 runtime_backend 相同，但 torch 路径返回空串（交给调用方走原 PyTorch 分支）。"""
    kind = runtime_backend(force_env)
    return "" if kind == "torch" else kind


def accelerator_name(backend: str = "") -> str:
    kind = backend or runtime_backend()
    if kind == "rknn":
        return "npu"
    if kind == "torch":
        return "cuda" if _torch_cuda() else "cpu"
    return "cpu"


def backend_plan(rknn_path, onnx_path, force_env: str = "") -> str:
    """返回 'rknn' | 'onnx' | ''（空串表示交给调用方走原 PyTorch 路径）。"""
    force = _force_name(force_env)
    rk = Path(rknn_path)
    ox = Path(onnx_path)
    if force in ("ort", "onnx", "cpu"):
        return "onnx" if ox.exists() and _ort_available() else ""
    if force in ("rknn", "npu"):
        if rk.exists() and rknn_backend.available():
            return "rknn"
        return "onnx" if ox.exists() and _ort_available() else ""
    if rknn_backend.available():
        if rk.exists():
            return "rknn"
        return "onnx" if ox.exists() and _ort_available() else ""
    if not rk.exists() and not ox.exists():
        return ""
    if not _torch_usable() or not _torch_cuda():
        return "onnx" if ox.exists() and _ort_available() else ""
    return ""


def _pick_ort_providers() -> list[str]:
    """自动挑选可用的 ONNX Runtime 执行提供者（TensorRT/CUDA/DirectML/OpenVINO/CPU）。"""
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers() or [])
    except Exception:
        return ["CPUExecutionProvider"]
    pref: list[str] = []
    for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider",
              "DmlExecutionProvider", "OpenVINOExecutionProvider"):
        if p in avail:
            pref.append(p)
    pref.append("CPUExecutionProvider")
    return pref


class OnnxRunner:
    """ONNXRuntime 推理封装（自动选择 GPU/核显 EP，失败回退 CPU）。"""

    kind = "onnx"

    def __init__(self, model_path, providers=None):
        import onnxruntime as ort
        self.path = str(model_path)
        use = list(providers) if providers else _pick_ort_providers()
        try:
            self._sess = ort.InferenceSession(self.path, providers=use)
        except Exception as exc:
            if use == ["CPUExecutionProvider"]:
                raise
            log.warning("ONNXRuntime EP %s 初始化失败（%s），回退 CPUExecutionProvider", use, exc)
            use = ["CPUExecutionProvider"]
            self._sess = ort.InferenceSession(self.path, providers=use)
        self.providers = [p for p in use if p.endswith("ExecutionProvider")]
        log.info("ONNXRuntime 后端: %s providers=%s", Path(self.path).name, self.providers)
        self._input_names = [i.name for i in self._sess.get_inputs()]

    def infer(self, *inputs):
        feed = {name: arr for name, arr in zip(self._input_names, inputs)}
        outs = self._sess.run(None, feed)
        return [np.asarray(o) for o in outs]

    def release(self):
        self._sess = None


def open_runner(rknn_path, onnx_path, label: str = "", force_env: str = "",
                core_env: str = "", default_mask: str = ""):
    """按 backend_plan 打开 RKNN 或 ONNX 推理器，返回 (runner, kind)。"""
    rk = Path(rknn_path)
    ox = Path(onnx_path)
    kind = backend_plan(rk, ox, force_env)
    if not kind:
        return None, ""
    if kind == "rknn":
        try:
            runner = rknn_backend.RknnRunner(rk, core_env=core_env, default_mask=default_mask)
            log.info("%s后端: RKNN NPU（%s）", label or "模型", rk.name)
            return runner, "rknn"
        except Exception as exc:
            log.warning("%s RKNN 加载失败（%s），尝试回退 ONNX", label or "模型", exc)
            if not (ox.exists() and _ort_available()):
                return None, ""
    try:
        runner = OnnxRunner(ox)
        log.info("%s后端: ONNXRuntime（%s）", label or "模型", ox.name)
        return runner, "onnx"
    except Exception as exc:
        log.warning("%s ONNX 加载失败: %s", label or "模型", exc)
        return None, ""


def open_runner_path(model_path, label: str = "", core_env: str = "", default_mask: str = ""):
    """按文件后缀直接打开推理器（模型热更新用），返回 (runner, kind)。"""
    p = Path(model_path)
    suffix = p.suffix.lower()
    if suffix == ".rknn":
        runner = rknn_backend.RknnRunner(p, core_env=core_env, default_mask=default_mask)
        log.info("%s后端: RKNN NPU（%s）", label or "模型", p.name)
        return runner, "rknn"
    if suffix == ".onnx":
        runner = OnnxRunner(p)
        log.info("%s后端: ONNXRuntime（%s）", label or "模型", p.name)
        return runner, "onnx"
    raise ValueError(f"不支持的模型格式: {p.name}（仅支持 .rknn / .onnx）")


def load_meta(meta_path) -> dict:
    """读取导出脚本生成的 meta.json（imgsz / names / num_classes）。"""
    try:
        data = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    names = data.get("names")
    if isinstance(names, dict):
        data["names"] = {int(k): str(v) for k, v in names.items()}
    elif isinstance(names, list):
        data["names"] = {i: str(v) for i, v in enumerate(names)}
    else:
        data["names"] = None
    return data


# ---------- YOLO 前/后处理（与 Ultralytics 预处理一致） ----------

def letterbox(im: np.ndarray, new_shape=640, color=(114, 114, 114)):
    """等比缩放并居中填充到 new_shape，返回 (图, 缩放比, (左填充, 上填充))。"""
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape[1] - nw) / 2.0, (new_shape[0] - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)


def yolo_input(letterboxed_bgr: np.ndarray, kind: str) -> np.ndarray:
    """把 letterbox 后的 BGR 图转成模型输入：RKNN=uint8 RGB NHWC(1,H,W,3)，ONNX=float32 RGB NCHW。"""
    rgb = cv2.cvtColor(letterboxed_bgr, cv2.COLOR_BGR2RGB)
    if kind == "rknn":
        # RKNNLite 需要带 batch 维的 NHWC 输入（与 lane3d/depth3d 一致），
        # 传 3 维 (H,W,3) 会 inference 返回 None
        return np.ascontiguousarray(rgb[None])
    x = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """纯 numpy 的 NMS，boxes 为 xyxy。"""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        ov = inter / np.maximum(a1 + a2 - inter, 1e-9)
        order = rest[ov <= iou_thr]
    return keep


def _head_matrix(output, cols: int) -> np.ndarray:
    """把 YOLO 头输出整理成 (N, cols) 矩阵，兼容 (1,cols,N) 与 (1,N,cols)。"""
    arr = np.asarray(output)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"YOLO 输出维度异常: {arr.shape}")
    if arr.shape[1] == cols:
        return arr
    if arr.shape[0] == cols:
        return arr.T
    raise ValueError(f"YOLO 输出形状不匹配（期望 {cols} 列）: {arr.shape}")


def _map_xyxy(xyxy: np.ndarray, ratio: float, pad) -> np.ndarray:
    left, top = pad
    out = xyxy.copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / ratio
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / ratio
    return out


def _is_head6(output) -> bool:
    """head6 六输出（3 尺度 box/cls 原始卷积）识别：list/tuple 共 6 个 4 维张量。"""
    return (isinstance(output, (list, tuple)) and len(output) == 6
            and all(np.asarray(o).ndim == 4 for o in output))


def _decode_head6(outputs, ratio: float, pad, conf: float = 0.25, iou: float = 0.7,
                  num_classes: int = 80):
    """解码 head6 六输出：box 原始 ltrb（网格单位）→ xywh，cls 原始 logits → sigmoid。"""
    boxes, scores = [], []
    for i, st in enumerate((8, 16, 32)):
        b = np.asarray(outputs[i], dtype=np.float32)
        c = np.asarray(outputs[i + 3], dtype=np.float32)
        while b.ndim > 3:
            b = b[0]
        while c.ndim > 3:
            c = c[0]
        if b.ndim != 3 or c.ndim != 3 or c.shape[0] != num_classes:
            raise ValueError(f"head6 输出形状不匹配: box={b.shape} cls={c.shape} classes={num_classes}")
        _, h, w = c.shape
        if b.shape[0] < 4 or b.shape[1] != h or b.shape[2] != w:
            raise ValueError(f"head6 box/cls 尺度不一致: box={b.shape} cls={c.shape}")
        gx = (np.arange(w, dtype=np.float32) + 0.5)[None, :]
        gy = (np.arange(h, dtype=np.float32) + 0.5)[:, None]
        l, t, r, bb = b[0], b[1], b[2], b[3]
        x1 = (gx - l) * st
        y1 = (gy - t) * st
        x2 = (gx + r) * st
        y2 = (gy + bb) * st
        boxes.append(np.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1],
                              axis=0).reshape(4, -1))
        scores.append((1.0 / (1.0 + np.exp(-np.clip(c, -30.0, 30.0)))).reshape(num_classes, -1))
    xywh = np.concatenate(boxes, axis=1).T  # (N, 4) xywh
    sc = np.concatenate(scores, axis=1)     # (K, N)
    cls = sc.argmax(0)
    score = sc[cls, np.arange(sc.shape[1])]
    keep = score > conf
    if not np.any(keep):
        return []
    xywh, cls, score = xywh[keep], cls[keep], score[keep]
    cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    xyxy = _map_xyxy(xyxy, ratio, pad)
    out = []
    for cidx in np.unique(cls):
        ids = np.where(cls == cidx)[0]
        for j in _nms_indices(xyxy[ids], score[ids], iou):
            i = int(ids[j])
            out.append((int(cls[i]), float(score[i]), [float(v) for v in xyxy[i]]))
    out.sort(key=lambda r: -r[1])
    return out


def decode_detect(output, ratio: float, pad, conf: float = 0.25, iou: float = 0.7,
                  num_classes: int = 80):
    """解码 YOLO 检测输出，返回按置信度降序的 [(cls_id, score, [x1,y1,x2,y2])]，坐标为原图像素。

    output 支持单张量（模型自带尾部解码，[1,4+K,N]）或 head6 六输出列表。
    """
    if _is_head6(output):
        return _decode_head6(output, ratio, pad, conf=conf, iou=iou, num_classes=num_classes)
    arr = _head_matrix(output, 4 + num_classes)
    xywh = arr[:, :4].astype(np.float32)
    scores_all = arr[:, 4:4 + num_classes]
    cls = scores_all.argmax(1)
    score = scores_all[np.arange(len(arr)), cls]
    keep = score > conf
    if not np.any(keep):
        return []
    xywh, cls, score = xywh[keep], cls[keep], score[keep]
    cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    xyxy = _map_xyxy(xyxy, ratio, pad)
    out = []
    for c in np.unique(cls):
        ids = np.where(cls == c)[0]
        for j in _nms_indices(xyxy[ids], score[ids], iou):
            i = int(ids[j])
            out.append((int(cls[i]), float(score[i]), [float(v) for v in xyxy[i]]))
    out.sort(key=lambda r: -r[1])
    return out


def _pose_matrix(output, num_classes: int, num_kpts: int):
    """整理 YOLO-pose 输出为 (N, cols)，并返回每个关键点的通道数。

    兼容关键点 2 通道（x,y）与 3 通道（x,y,visibility）：不同权重/导出批次
    关键点维度不同（如 14 列 vs 18 列），按实际输出列数自动识别。
    """
    arr = np.asarray(output)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"YOLO-pose 输出维度异常: {arr.shape}")
    for kdim in (3, 2):
        cols = 4 + num_classes + num_kpts * kdim
        if arr.shape[1] == cols:
            return arr, kdim
        if arr.shape[0] == cols:
            return arr.T, kdim
    raise ValueError(
        f"YOLO-pose 输出形状不匹配（期望 {4 + num_classes + num_kpts * 2} 或 "
        f"{4 + num_classes + num_kpts * 3} 列）: {arr.shape}")


def decode_pose(output, ratio: float, pad, conf: float = 0.18, iou: float = 0.7,
                num_classes: int = 2, num_kpts: int = 4):
    """解码 YOLO-pose 输出（车牌检测），返回 [(cls_id, score, [x1,y1,x2,y2], [[x,y]×4])]，坐标为原图像素。"""
    arr, kdim = _pose_matrix(output, num_classes, num_kpts)
    scores_all = arr[:, 4:4 + num_classes]
    cls = scores_all.argmax(1)
    score = scores_all[np.arange(len(arr)), cls]
    keep = score > conf
    if not np.any(keep):
        return []
    arr, cls, score = arr[keep], cls[keep], score[keep]
    xywh = arr[:, :4].astype(np.float32)
    cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    xyxy = _map_xyxy(xyxy, ratio, pad)
    left, top = pad
    kpts = arr[:, 4 + num_classes:4 + num_classes + kdim * num_kpts].astype(np.float32)
    kpts = kpts.reshape(-1, num_kpts, kdim)[..., :2].copy()
    kpts[..., 0] = (kpts[..., 0] - left) / ratio
    kpts[..., 1] = (kpts[..., 1] - top) / ratio
    out = []
    for c in np.unique(cls):
        ids = np.where(cls == c)[0]
        for j in _nms_indices(xyxy[ids], score[ids], iou):
            i = int(ids[j])
            out.append((
                int(cls[i]),
                float(score[i]),
                [float(v) for v in xyxy[i]],
                [[float(p[0]), float(p[1])] for p in kpts[i]],
            ))
    out.sort(key=lambda r: -r[1])
    return out
