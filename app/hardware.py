# -*- coding: utf-8 -*-
"""设备硬件探针与路由中心（纯探测 + 策略路由，不执行推理）。

把本机硬件归一成 5 个标准 profile，并给出底层后端配置与资源策略：

    profile              触发条件                         检测流    模型输入     后端
    gpu_ultra            独显且显存 >= 6GB                 4K 原生   960x960*    desktop_gpu
    gpu_standard         独显 < 6GB / 核显 / CPU 兜底       1080p     960x544*    desktop_gpu
    npu_dual_highres     RK3576/RK3588 且内存 >= 8GB        1080p     960x544     rockchip_npu (多核)
    npu_single_sniper    RK3568 + CCTV_SCENE=small_target  720p+4K   960x544     rockchip_npu (1核)
    npu_single_balanced  RK3568 默认                        720p      960x544     rockchip_npu (1核)

表中模型输入是默认模型（YOLO26s）的占位值；* 桌面 PyTorch 按设备动态取 960/640
方形输入，运行时 route()/policy() 会用实际加载检测器的尺寸覆盖该字段。

环境变量覆盖：CCTV_PROFILE、CCTV_SCENE、CCTV_DETECT_STREAM、CCTV_DETECT_QUALITY、
CCTV_OCR_EDGE_GAP、CCTV_CV2_THREADS。
"""
from __future__ import annotations

import logging
import os
import platform
import re
import subprocess
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

# 各瑞芯微 SoC 的 NPU 核数（读不到 debugfs 时兜底）；未知型号按 1 核保守处理
_NPU_CORES_BY_SOC = {
    "rk1808": 1,
    "rk3566": 1,
    "rk3568": 1,
    "rk3576": 2,
    "rk3588": 3,
    "rk3588s": 3,
}

# 5 档 profile 矩阵（触发逻辑见 select_profile）
_PROFILES: dict[str, dict] = {
    "gpu_ultra": {
        "backend": "desktop_gpu", "decode": "nvdec+cuda+npp+tensorrt",
        "detect_quality": "source", "dual_stream": False,
        "model": "yolo26s", "input": [960, 960], "target_fps": 60,
        "light_ocr": False, "ocr_gap": 0.25, "ocr_batch": 2, "cv2_threads": 0,
    },
    "gpu_standard": {
        "backend": "desktop_gpu", "decode": "hwdec+ort/trt",
        "detect_quality": "1080p", "dual_stream": False,
        "model": "yolo26s", "input": [960, 544], "target_fps": 60,
        "light_ocr": False, "ocr_gap": 0.25, "ocr_batch": 2, "cv2_threads": 0,
    },
    "npu_dual_highres": {
        "backend": "rockchip_npu", "decode": "mpp+rga",
        "detect_quality": "1080p", "dual_stream": True,
        "model": "yolo26s", "input": [960, 544], "target_fps": 60,
        # OCR 与主检测共用两个 NPU 核：批量/间隔压小一点，避免连续 OCR 把检测推理
        # 从 26ms 拖到 30ms+、帧率压在 50 附近（自适应间隔仍会按帧率再放宽）
        "light_ocr": False, "ocr_gap": 1.0, "ocr_batch": 2, "cv2_threads": 0,
    },
    "npu_single_sniper": {
        "backend": "rockchip_npu", "decode": "mpp+rga",
        "detect_quality": "720p", "dual_stream": True, "sniper": True,
        "model": "yolo26s", "input": [960, 544], "target_fps": 50,
        "light_ocr": True, "ocr_gap": 2.0, "ocr_batch": 1, "cv2_threads": 1,
    },
    "npu_single_balanced": {
        "backend": "rockchip_npu", "decode": "mpp+rga",
        "detect_quality": "720p", "dual_stream": True, "sniper": False,
        "model": "yolo26s", "input": [960, 544], "target_fps": 60,
        "light_ocr": True, "ocr_gap": 2.0, "ocr_batch": 1, "cv2_threads": 1,
    },
    "cpu": {
        "backend": "cpu", "decode": "soft",
        "detect_quality": "", "dual_stream": False,
        "model": "yolo26s", "input": [640, 640], "target_fps": 30,
        "light_ocr": False, "ocr_gap": 1.0, "ocr_batch": 1, "cv2_threads": 0,
    },
}

_LEGACY_TIER = {
    "gpu_ultra": "gpu",
    "gpu_standard": "gpu",
    "npu_dual_highres": "npu_multi",
    "npu_single_sniper": "npu_single",
    "npu_single_balanced": "npu_single",
    "cpu": "cpu",
}


def _cpu_cores() -> int:
    try:
        return max(1, int(os.cpu_count() or 1))
    except Exception:
        return 1


def _mem_total_mb() -> int:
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
    try:
        text = Path("/sys/kernel/debug/rknpu/load").read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return 0
    cores = re.findall(r"Core\s*\d+", text)
    if cores:
        return len(set(cores))
    return len(re.findall(r"\d+\s*%", text))


def _is_jetson() -> bool:
    """NVIDIA Jetson（Orin / Xavier / Nano）：ARM64 + Tegra 设备树/nv_tegra_release。"""
    try:
        if platform.machine().lower() not in ("aarch64", "arm64"):
            return False
        if Path("/etc/nv_tegra_release").exists():
            return True
        for p in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model",
                  "/proc/device-tree/compatible"):
            try:
                text = Path(p).read_bytes().decode("utf-8", "ignore").lower()
            except Exception:
                continue
            if any(k in text for k in ("jetson", "orin", "xavier", "tegra")):
                return True
    except Exception:
        pass
    return False


def _vendor_from_name(name: str) -> str:
    low = str(name or "").lower()
    for vendor, keys in (
        ("nvidia", ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx", "jetson", "tegra")),
        ("amd", ("amd", "radeon", "navi", "advanced micro devices")),
        ("intel", ("intel", "iris", "uhd graphics", "hd graphics", "arc ")),
    ):
        if any(k in low for k in keys):
            return vendor
    return ""


def _sysfs_gpu_vendors() -> list[str]:
    """Linux /sys/class/drm 下 GPU 厂商（0x10de NVIDIA / 0x1002 AMD / 0x8086 Intel）。"""
    found: list[str] = []
    try:
        for card in Path("/sys/class/drm").glob("card[0-9]*"):
            try:
                vid = (card / "device" / "vendor").read_text().strip().lower()
            except Exception:
                continue
            name = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}.get(vid, "")
            if name and name not in found:
                found.append(name)
    except Exception:
        pass
    return found


def _windows_gpu_names() -> list[str]:
    """Windows 下通过 CIM 查询显卡名称（无 torch 时兜底识别 Intel/AMD/NVIDIA）。"""
    if os.name != "nt":
        return []
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
            capture_output=True, text=True, timeout=4,
        )
        return [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    except Exception:
        return []


def _gpu_probe() -> dict:
    """探测 GPU（NVIDIA / AMD / Intel，含 Jetson）：名称、显存、厂商。"""
    info = {"available": False, "name": "", "vram_mb": 0, "vendor": "", "torch_cuda": False}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = str(getattr(props, "name", "") or "")
            vendor = _vendor_from_name(name) or "nvidia"
            info.update(available=True, name=name,
                        vram_mb=int(getattr(props, "total_memory", 0) // (1024 * 1024)),
                        vendor=vendor, torch_cuda=True)
    except Exception:
        pass
    if not info["available"]:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            line = (r.stdout or "").strip().splitlines()[0]
            parts = [x.strip() for x in line.split(",")]
            info.update(available=True, vendor="nvidia", name=parts[0],
                        vram_mb=int(float(parts[1])))
        except Exception:
            pass
    if not info["available"]:
        names = _windows_gpu_names()
        if not names:
            vendors = _sysfs_gpu_vendors()
            if vendors:
                names = [v.upper() + " GPU" for v in vendors]
        if names:
            # 优先独显（NVIDIA/AMD），再退 Intel 核显
            ranked = sorted(names, key=lambda n: (
                0 if _vendor_from_name(n) == "nvidia" else
                1 if _vendor_from_name(n) == "amd" else 2
            ))
            chosen = ranked[0]
            info.update(available=True, name=chosen, vendor=_vendor_from_name(chosen))
    return info


def _ort_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers() or [])
    except Exception:
        return []


def _openvino_available() -> bool:
    try:
        import openvino  # noqa: F401
        return True
    except Exception:
        return False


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
    gpu = _gpu_probe()
    jetson = _is_jetson()
    providers = _ort_providers()
    openvino = _openvino_available()
    # 归一化“设备类型”（不是只有 RK3568 和桌面独显两种）
    if npu_available or soc.startswith("rk"):
        device_kind = "rockchip_npu"
    elif jetson and gpu.get("available"):
        device_kind = "jetson"
    elif gpu.get("available"):
        device_kind = {
            "nvidia": "desktop_nvidia",
            "amd": "desktop_amd",
            "intel": "desktop_intel",
        }.get(gpu.get("vendor") or "", "desktop_gpu")
    else:
        device_kind = "cpu"
    capabilities: list[str] = ["cpu"]
    if device_kind == "rockchip_npu":
        capabilities += ["rockchip_npu", "mpp"]
    if gpu.get("available"):
        if gpu.get("vendor") == "nvidia":
            capabilities += ["gpu", "nvdec"]
        elif gpu.get("vendor") == "amd":
            capabilities += ["gpu", "amd_gpu"]
        elif gpu.get("vendor") == "intel":
            capabilities += ["gpu", "intel_gpu"]
        else:
            capabilities += ["gpu"]
        if gpu.get("torch_cuda"):
            capabilities.append("cuda" if gpu.get("vendor") == "nvidia" else "rocm")
    if jetson:
        capabilities.append("jetson")
    for prov, cap in (("TensorrtExecutionProvider", "tensorrt"),
                      ("CUDAExecutionProvider", "ort_cuda"),
                      ("DmlExecutionProvider", "directml"),
                      ("OpenVINOExecutionProvider", "ort_openvino")):
        if prov in providers:
            capabilities.append(cap)
    if openvino:
        capabilities.append("openvino")
    if os.name == "nt" and gpu.get("available"):
        capabilities.append("d3d11va")
    elif os.name != "nt" and gpu.get("available"):
        capabilities.append("vaapi")
    hwdec: list[str] = []
    if device_kind == "rockchip_npu":
        hwdec.append("mpp")
    if gpu.get("available"):
        if gpu.get("vendor") == "nvidia":
            hwdec.append("nvdec")
        elif gpu.get("vendor") == "intel":
            hwdec.append("qsv")
        elif gpu.get("vendor") == "amd":
            hwdec.append("amf")
        hwdec.append("d3d11va" if os.name == "nt" else "vaapi")
    return {
        "platform": platforms,
        "soc": soc,
        "arch": platform.machine(),
        "cpu_cores": _cpu_cores(),
        "mem_total_mb": _mem_total_mb(),
        "npu_available": bool(npu_available),
        "npu_cores": int(npu_cores),
        "gpu": gpu,
        "gpu_name": gpu["name"],
        "gpu_vram_mb": int(gpu["vram_mb"]),
        "gpu_vendor": gpu["vendor"],
        "device_kind": device_kind,
        "jetson": bool(jetson),
        "onnx_providers": providers,
        "openvino": bool(openvino),
        "capabilities": capabilities,
        "hwdec": sorted(set(hwdec)),
    }


@lru_cache(maxsize=1)
def runtime_device() -> str:
    """当前实际推理设备：npu / cuda:0 / cpu（与 detector.device 口径一致）。"""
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


def select_profile(device: str = "") -> str:
    """按能力探测结果选择 profile（RK NPU / Jetson / NVIDIA / AMD / Intel / 纯 CPU）。"""
    env = (os.environ.get("CCTV_PROFILE") or "").strip().lower()
    if env in _PROFILES:
        return env
    # 服务端下发的设备优化模板可指定硬件档位（人工调优结果，环境变量仍优先）
    try:
        from . import device_plan

        plan_prof = str(device_plan.runtime_value("profile", "") or "").strip().lower()
        if plan_prof in _PROFILES:
            return plan_prof
    except Exception:
        pass
    info = profile()
    kind = str(info.get("device_kind") or "cpu")
    caps = set(info.get("capabilities") or [])
    mem = int(info.get("mem_total_mb") or 0)
    cores = int(info.get("npu_cores") or 0)
    vram = int(info.get("gpu_vram_mb") or 0)
    if kind == "rockchip_npu" or bool(info.get("npu_available")):
        if cores >= 2 and mem >= 7500:
            return "npu_dual_highres"
        scene = (os.environ.get("CCTV_SCENE") or "").strip().lower()
        if scene in ("small_target", "sniper", "far"):
            return "npu_single_sniper"
        return "npu_single_balanced"
    if kind == "jetson":
        return "gpu_ultra" if vram >= 12288 else "gpu_standard"
    if kind == "desktop_nvidia" or (kind == "desktop_amd" and "rocm" in caps):
        return "gpu_ultra" if vram >= 6144 else "gpu_standard"
    if kind in ("desktop_amd", "desktop_intel", "desktop_gpu"):
        return "gpu_standard"
    dev = str(device or "").strip().lower()
    if dev.startswith(("cuda", "gpu")):
        return "gpu_standard"
    return "cpu"


def tier_for(device: str = "") -> str:
    """兼容旧接口：npu_single / npu_multi / gpu / cpu。"""
    return _LEGACY_TIER.get(select_profile(device), "cpu")


def _loaded_model_info() -> tuple[str, list[int] | None]:
    """当前实际加载检测模型的名称与输入尺寸 [w, h]；未加载时返回空。

    profile 表里的 model/input 只是默认占位：模型可被云端下发/页面切换替换，
    这里优先从云端同步到的版本名解析模型族，解析不到再用权重文件名。
    """
    try:
        from . import pipeline
        det = getattr(pipeline, "_detector", None)
        if det is None:
            return "", None
        name = ""
        try:
            from . import cloud_sync
            ver = str(cloud_sync.status().get("det_model_version") or "")
            m = re.search(r"(yolo\d+[a-z]?)", ver, re.I)
            if m:
                name = m.group(1)
        except Exception:
            pass
        if not name:
            stem = Path(str(getattr(det, "model_path", "") or "")).stem
            parts = stem.split("_")
            name = parts[0] if len(parts) >= 2 and parts[1].isdigit() else stem
        hw = getattr(det, "input_hw", None) or ()
        inp = None
        if isinstance(hw, (tuple, list)) and len(hw) == 2:
            inp = [int(hw[1]), int(hw[0])]
        return name, inp
    except Exception:
        return "", None


def route(device: str = "") -> dict:
    """返回当前 profile 的完整路由配置（能力探测 + 后端/解码/推理路径/模型输入）。"""
    name = select_profile(device)
    prof = dict(_PROFILES.get(name) or _PROFILES["cpu"])
    info = profile()
    kind = str(info.get("device_kind") or "cpu")
    caps = set(info.get("capabilities") or [])
    dev = str(device or "").strip() or runtime_device()
    backend = str(prof.get("backend") or "cpu")
    decode = str(prof.get("decode") or "soft")
    if backend == "rockchip_npu":
        avail = max(1, min(3, int(info.get("npu_cores") or 1)))
        prof["npu_cores"] = avail if name == "npu_dual_highres" else 1
        try:
            from . import device_plan

            ov_cores = int(device_plan.runtime_value("npu_cores", 0) or 0)
            if ov_cores > 0:
                prof["npu_cores"] = max(1, min(3, min(avail, ov_cores)))
        except Exception:
            pass
        decode = "mpp+rga"
    else:
        prof["npu_cores"] = 0
        win = os.name == "nt"
        if kind == "jetson":
            decode = "nvdec+cuda/npp+tensorrt" if "tensorrt" in caps else "nvdec+cuda+npp"
        elif kind == "desktop_nvidia":
            decode = "nvdec+cuda+npp+tensorrt"
        elif kind == "desktop_amd":
            if "rocm" in caps or "ort_cuda" in caps:
                decode = ("d3d11va/amf+" if win else "vaapi/amf+") + (
                    "rocm+ort" if "rocm" in caps else "ort_cuda")
            elif "directml" in caps:
                decode = "d3d11va+directml"
            elif "openvino" in caps or "ort_openvino" in caps:
                decode = ("d3d11va+" if win else "vaapi+") + "openvino"
            else:
                decode = ("d3d11va+" if win else "vaapi+") + "cpu"
        elif kind == "desktop_intel":
            if "directml" in caps:
                decode = "d3d11va+directml"
            elif "openvino" in caps or "ort_openvino" in caps:
                decode = ("d3d11va+qsv+" if win else "vaapi+") + "openvino"
            else:
                decode = ("d3d11va+qsv+" if win else "vaapi+") + "cpu"
        elif kind == "desktop_gpu":
            decode = "hwdec+cpu"
        else:
            decode = ("openvino" if ("openvino" in caps or "ort_openvino" in caps)
                      else "soft+onnx_cpu")
    prof["backend"] = backend
    prof["decode"] = decode
    prof["profile"] = name
    prof["tier"] = _LEGACY_TIER.get(name, "cpu")
    prof["device"] = dev
    prof["device_kind"] = kind
    prof["soc"] = info.get("soc") or ""
    prof["mem_total_mb"] = info.get("mem_total_mb") or 0
    prof["gpu_name"] = info.get("gpu_name") or ""
    prof["gpu_vram_mb"] = info.get("gpu_vram_mb") or 0
    prof["gpu_vendor"] = info.get("gpu_vendor") or ""
    prof["capabilities"] = sorted(caps)
    prof["onnx_providers"] = list(info.get("onnx_providers") or [])
    prof["hwdec"] = list(info.get("hwdec") or [])
    mname, minp = _loaded_model_info()
    if mname:
        prof["model"] = mname
    if minp:
        prof["input"] = minp
    return prof


def policy(device: str = "") -> dict:
    """按 profile 返回资源策略（兼容旧字段：tier/dual_stream/detect_quality/light_ocr/...）。"""
    dev = str(device or "").strip().lower()
    if not dev or dev in ("auto", "unknown"):
        dev = runtime_device()
    name = select_profile(dev)
    prof = _PROFILES.get(name) or _PROFILES["cpu"]
    pol = {
        "tier": _LEGACY_TIER.get(name, "cpu"),
        "profile": name,
        "device": dev,
        "dual_stream": bool(prof.get("dual_stream")),
        "detect_quality": str(prof.get("detect_quality") or ""),
        "light_ocr": bool(prof.get("light_ocr")),
        "ocr_gap": float(prof.get("ocr_gap") or 1.0),
        "ocr_batch": int(prof.get("ocr_batch") or 1),
        "cv2_threads": int(prof.get("cv2_threads") or 0),
        "sniper": bool(prof.get("sniper")),
        "model_input": list(prof.get("input") or [640, 640]),
        "backend": str(prof.get("backend") or "cpu"),
        "npu_cores": int(route(dev).get("npu_cores") or 0),
        "device_kind": str(profile().get("device_kind") or "cpu"),
    }
    info = profile()
    soc = str(info.get("soc") or "").lower()
    mem = int(info.get("mem_total_mb") or 0)
    if 0 < mem < 1500:
        pol["light_ocr"] = True
        pol["ocr_batch"] = 1
        pol["ocr_gap"] = max(float(pol["ocr_gap"]), 2.0)
        pol["low_mem"] = True
    if pol["tier"] == "cpu" and soc.startswith("rk"):
        pol["light_ocr"] = True
        pol["ocr_batch"] = 1
        pol["ocr_gap"] = max(float(pol["ocr_gap"]), 1.0)
    env_gap = os.environ.get("CCTV_OCR_EDGE_GAP", "").strip()
    if env_gap:
        try:
            pol["ocr_gap"] = float(env_gap)
        except ValueError:
            pass
    try:
        _mname, _minp = _loaded_model_info()
        if _minp:
            pol["model_input"] = _minp
    except Exception:
        pass
    # 设备优化模板（服务端按机型+平台固化）里的运行时参数覆盖档位默认值；
    # 页面手工选择 / 环境变量的优先级仍在其后
    try:
        from . import device_plan

        ov = device_plan.policy_overrides()
        if ov.get("detect_quality"):
            pol["detect_quality"] = ov["detect_quality"]
        pol["dual_stream"] = bool(ov.get("dual_stream", pol["dual_stream"]))
        pol["ocr_gap"] = float(ov.get("ocr_gap") or pol["ocr_gap"])
        pol["ocr_batch"] = int(ov.get("ocr_batch") or pol["ocr_batch"])
        if int(ov.get("cv2_threads") or 0) > 0:
            pol["cv2_threads"] = int(ov["cv2_threads"])
    except Exception:
        pass
    try:
        # Web 页面选择的检测流参数（环境变量 CCTV_DETECT_QUALITY 优先级更高）
        from . import det_stream
        saved_q = det_stream.pinned_quality()
        if saved_q:
            pol["detect_quality"] = saved_q
    except Exception:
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
    """供 /api/status 暴露：硬件画像 + 当前 profile/路由/策略。"""
    info = dict(profile())
    try:
        info["profile"] = select_profile()
        info["route"] = route()
        info["policy"] = policy()
    except Exception:
        info["policy"] = {}
    return info
