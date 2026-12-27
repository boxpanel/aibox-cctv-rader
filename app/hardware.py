# -*- coding: utf-8 -*-
"""设备硬件能力探测与资源策略：按当前硬件自动分配推理/解码/OCR 资源。

要适配的设备可能有几十种（RK3566/RK3568 单核 NPU、RK3588/RK3576 多核 NPU、
x86 桌面 GPU / 纯 CPU、ARM 盒子……），靠硬编码机型判断强弱不可维护。
这里统一探测本机硬件，归一成能力档位（tier），并给出一套资源策略（policy）：

    tier          dual_stream  detect_quality  light_ocr  ocr_gap  ocr_batch
    npu_single    True         720p            True       2.0      1
    npu_multi     False        -               False      0.5      2
    gpu           False        -               False      0.25     2
    cpu           False        -               False      1.0      1

- dual_stream：高分辨率源是否给检测单独解一路低分辨率流（显示端仍透传原画质）；
  检测流选 720p（而非 1080p）：模型输入只有 192~320，1080p 缩放到输入尺寸的
  CPU 开销与内存拷贝更大，会抢检测线程的 CPU（实测 RK3568 上 1080p 只能 ~45fps，
  720p 可到 50~55fps）；
- light_ocr：车牌 OCR 关闭多路 TTA 与分带扫描，把 NPU 让给整车检测；
- ocr_gap / ocr_batch：OCR 提交间隔（秒）与每轮最多车辆数；
- cv2_threads：OpenCV 缩放线程数（0 表示保持默认，低配设备限制线程避免抢 CPU）。

环境变量可覆盖（排查/特例机型微调）：
    CCTV_DETECT_STREAM=0/1   CCTV_DETECT_QUALITY=1080p/720p
    CCTV_OCR_EDGE_GAP=秒     CCTV_CV2_THREADS=线程数
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

# 各瑞芯微 SoC 的 NPU 核数（读不到 debugfs 时兜底）；未知型号按 1 核保守处理
_NPU_CORES_BY_SOC = {
    "rk1808": 1,
    "rk3566": 1,
    "rk3568": 1,
    "rk3576": 3,
    "rk3588": 3,
    "rk3588s": 3,
}

_TIERS = {
    "npu_single": {"dual_stream": True, "detect_quality": "720p",
                   "light_ocr": True, "ocr_gap": 2.0, "ocr_batch": 1, "cv2_threads": 1},
    "npu_multi": {"dual_stream": False, "detect_quality": "",
                  "light_ocr": False, "ocr_gap": 0.5, "ocr_batch": 2, "cv2_threads": 0},
    "gpu": {"dual_stream": False, "detect_quality": "",
            "light_ocr": False, "ocr_gap": 0.25, "ocr_batch": 2, "cv2_threads": 0},
    "cpu": {"dual_stream": False, "detect_quality": "",
            "light_ocr": False, "ocr_gap": 1.0, "ocr_batch": 1, "cv2_threads": 0},
}


def _cpu_cores() -> int:
    try:
        return max(1, int(os.cpu_count() or 1))
    except Exception:
        return 1


def _mem_total_mb() -> int:
    """物理内存总量（MB），取不到返回 0。"""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return int(ms.ullTotalPhys / (1024 * 1024))
        except Exception:
            pass
        return 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0


def _npu_cores_from_sysfs() -> int:
    """从 rknpu debugfs 负载文本里数 NPU 核数（如 'NPU load: Core0: 0%, Core1: ...'）。"""
    try:
        text = Path("/sys/kernel/debug/rknpu/load").read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return 0
    cores = re.findall(r"Core\s*\d+", text)
    if cores:
        return len(set(cores))
    return len(re.findall(r"\d+\s*%", text))


@lru_cache(maxsize=1)
def profile() -> dict:
    """本机硬件画像（探测一次后缓存）。"""
    try:
        from . import rknn_backend
        soc = rknn_backend.soc_name() or ""
        npu_available = rknn_backend.available()
    except Exception:
        soc, npu_available = "", False
    platforms = ""
    try:
        from . import edge_infer
        platforms = edge_infer.platform_name()
    except Exception:
        pass
    npu_cores = 0
    if npu_available or soc.startswith("rk"):
        npu_cores = _npu_cores_from_sysfs() or _NPU_CORES_BY_SOC.get(soc, 0)
        if npu_cores <= 0 and npu_available:
            npu_cores = 1
    return {
        "platform": platforms,
        "soc": soc,
        "cpu_cores": _cpu_cores(),
        "mem_total_mb": _mem_total_mb(),
        "npu_available": bool(npu_available),
        "npu_cores": int(npu_cores),
    }


@lru_cache(maxsize=1)
def runtime_device() -> str:
    """当前实际推理设备：npu / cuda / cpu（与 detector.device 口径一致）。"""
    try:
        from . import rknn_backend
        if rknn_backend.available():
            return "npu"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def tier_for(device: str = "") -> str:
    """按当前设备能力归成档位：npu_single / npu_multi / gpu / cpu。"""
    dev = str(device or "").strip().lower()
    if not dev or dev in ("auto", "unknown"):
        dev = runtime_device()
    if dev.startswith("npu"):
        info = profile()
        return "npu_multi" if int(info.get("npu_cores") or 0) >= 2 else "npu_single"
    if dev.startswith(("cuda", "gpu")):
        return "gpu"
    return "cpu"


def policy(device: str = "") -> dict:
    """按设备档位返回资源策略（含内存约束与环境变量覆盖）。"""
    dev = str(device or "").strip().lower()
    if not dev or dev in ("auto", "unknown"):
        dev = runtime_device()
    tier = tier_for(dev)
    pol = dict(_TIERS[tier])
    pol["tier"] = tier
    pol["device"] = dev
    pol["cv2_threads"] = int(pol.get("cv2_threads") or 0)
    info = profile()
    soc = str(info.get("soc") or "").lower()
    mem = int(info.get("mem_total_mb") or 0)
    # 小内存盒子：减少 OCR 次数与并发，避免换页拖慢检测
    if 0 < mem < 1500:
        pol["light_ocr"] = True
        pol["ocr_batch"] = 1
        pol["ocr_gap"] = max(float(pol["ocr_gap"]), 2.0)
        pol["low_mem"] = True
    # 瑞芯微板子即使 NPU 不可用（退 ONNX 软跑）也属于低算力设备：OCR 同样要轻量化
    if tier == "cpu" and soc.startswith("rk"):
        pol["light_ocr"] = True
        pol["ocr_batch"] = 1
        pol["ocr_gap"] = max(float(pol["ocr_gap"]), 1.0)
    # 环境变量覆盖（排查/特殊机型）
    env_gap = os.environ.get("CCTV_OCR_EDGE_GAP", "").strip()
    if env_gap:
        try:
            pol["ocr_gap"] = float(env_gap)
        except ValueError:
            pass
    env_q = os.environ.get("CCTV_DETECT_QUALITY", "").strip()
    if env_q:
        pol["detect_quality"] = env_q
    env_flag = os.environ.get("CCTV_DETECT_STREAM", "").strip().lower()
    if env_flag in ("0", "off", "false", "no"):
        pol["dual_stream"] = False
    elif env_flag in ("1", "on", "true", "yes"):
        pol["dual_stream"] = True
    env_th = os.environ.get("CCTV_CV2_THREADS", "").strip()
    if env_th:
        try:
            pol["cv2_threads"] = max(0, int(env_th))
        except ValueError:
            pass
    return pol


def describe() -> dict:
    """供 /api/status 暴露：硬件画像 + 当前档位策略。"""
    info = dict(profile())
    try:
        info["policy"] = policy()
    except Exception:
        info["policy"] = {}
    return info
