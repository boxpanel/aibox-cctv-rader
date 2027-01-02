# -*- coding: utf-8 -*-
"""设备优化方案（服务端按 机型+平台 固化的模板）本地缓存与读取。

流程：客户端首次启动向服务端拉取本机型已固化模板 -> 下载模板指定的模型产物 ->
把参数写入 models/device_plan.json；检测/跟踪/硬件策略等模块从这里读取生效值。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = ROOT / "models" / "device_plan.json"
# 安装时由 tools/probe_hardware.py --write 写入的硬件绑定信息（机型/平台/NPU 核数/档位）
DEVICE_INFO_PATH = ROOT / ".cctv_device.json"

RUNTIME_DEFAULTS: dict = {
    "conf": 0.42,
    "min_conf": {"person": 0.5, "bicycle": 0.45, "bus": 0.55, "truck": 0.5},
    "confirm_hits": 4,
    "profile": "",
    "detect_quality": "",
    "dual_stream": True,
    "ocr_gap": 1.0,
    "ocr_batch": 2,
    "cv2_threads": 0,
    "npu_cores": 0,
    "rknn_quant": "int8",
    "autotune": True,
    "far": {},
}

_cache_lock = threading.Lock()
_cache: dict = {"mtime": None, "data": {}}
_info_cache: dict = {"mtime": None, "data": {}}


_VENDOR_PREFIXES = ("friendlyelec", "rockchip", "radxa", "orangepi", "bananapi", "banana pi")


def _norm_name(value: str) -> str:
    """机型名归一：去掉厂商前缀、空白统一成短横线（"FriendlyElec NanoPi M5" → "NanoPi-M5"）。"""
    s = re.sub(r"\s+", " ", str(value or "").strip())[:64]
    low = s.lower()
    for vendor in _VENDOR_PREFIXES:
        if low.startswith(vendor + " "):
            s = s[len(vendor):].strip()
            break
    return re.sub(r"\s+", "-", s)


def device_info() -> dict:
    """安装时写入的硬件绑定信息（.cctv_device.json，按文件 mtime 缓存）。"""
    try:
        st = DEVICE_INFO_PATH.stat()
        mtime = (st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    with _cache_lock:
        if _info_cache["mtime"] == mtime:
            return _info_cache["data"]
    try:
        data = json.loads(DEVICE_INFO_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    with _cache_lock:
        _info_cache["mtime"] = mtime
        _info_cache["data"] = data
    return data


def hw_spec() -> dict:
    """硬件规格：SoC（CPU 型号）、NPU 核数、内存容量（MB / GB）。

    优先读安装绑定 .cctv_device.json，缺失字段时回退 app.hardware 的硬件画像。
    同一款板卡可能有不同配置（内存/NPU 核数/SoC），模板按「型号名-CPU型号-NPU核数-内存」区分。
    """
    info = device_info()
    soc = str(info.get("soc") or info.get("platform") or "").strip().lower()
    try:
        npu_cores = int(info.get("npu_cores") or 0)
    except (TypeError, ValueError):
        npu_cores = 0
    try:
        mem_mb = int(info.get("mem_mb") or info.get("mem_total_mb") or 0)
    except (TypeError, ValueError):
        mem_mb = 0
    if not (soc and npu_cores and mem_mb):
        try:
            from . import hardware

            hp = hardware.profile()
            soc = soc or str(hp.get("soc") or hp.get("platform") or "").strip().lower()
            npu_cores = npu_cores or int(hp.get("npu_cores") or 0)
            mem_mb = mem_mb or int(hp.get("mem_total_mb") or 0)
        except Exception:
            pass
    mem_gb = int(round(mem_mb / 1024.0)) if mem_mb > 0 else 0
    return {"soc": soc, "npu_cores": npu_cores, "mem_mb": mem_mb, "mem_gb": mem_gb}


def _model_base() -> str:
    """型号名（不含配置后缀）：安装绑定 > 板卡型号 > CLOUD_DEVICE_ID > 平台名。"""
    bound = str(device_info().get("device_model") or "").strip()
    if bound:
        return _norm_name(bound)
    try:
        raw = Path("/proc/device-tree/model").read_bytes().decode("utf-8", "ignore")
        raw = raw.replace("\x00", "").strip()
        if raw:
            return _norm_name(raw)
    except Exception:
        pass
    raw = os.getenv("CLOUD_DEVICE_ID", "").strip()
    if raw:
        return _norm_name(raw)
    try:
        from . import edge_infer

        return _norm_name(edge_infer.platform_name())
    except Exception:
        return ""


def device_model() -> str:
    """设备完整型号 = 型号名-CPU型号，如 NanoPi-M5-rk3576。

    NPU 核数随 CPU/SoC 固定（rk3568=1 核、rk3576=2 核、rk3588=3 核），内存占用实测不足 50%
    不影响选型，因此只用「型号名-CPU型号」区分云端设备模板；
    显式设置 CCTV_DEVICE_MODEL 时原样归一返回（作为管理员手工覆盖模板 key）。
    """
    raw = os.getenv("CCTV_DEVICE_MODEL", "").strip()
    if raw:
        return _norm_name(raw)
    base = _model_base()
    soc = hw_spec()["soc"]
    if base and soc and soc not in base.lower():
        return f"{base}-{soc}"
    return base or soc


def platform_name() -> str:
    try:
        from . import edge_infer

        return edge_infer.platform_name()
    except Exception:
        return ""


def load() -> dict:
    """读取本地已应用的设备方案（按文件 mtime 缓存）。"""
    try:
        st = PLAN_PATH.stat()
        mtime = (st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    with _cache_lock:
        if _cache["mtime"] == mtime:
            return _cache["data"]
    try:
        data = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    with _cache_lock:
        _cache["mtime"] = mtime
        _cache["data"] = data
    return data


def save(bundle: dict) -> None:
    """原子写入本地设备方案文件。"""
    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PLAN_PATH.with_name(PLAN_PATH.name + ".tmp")
    tmp.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, PLAN_PATH)
    with _cache_lock:
        _cache["mtime"] = None
        _cache["data"] = {}


def config() -> dict:
    cfg = load().get("config")
    return cfg if isinstance(cfg, dict) else {}


def runtime() -> dict:
    rt = config().get("runtime")
    merged = json.loads(json.dumps(RUNTIME_DEFAULTS, ensure_ascii=False))
    if isinstance(rt, dict):
        for k, v in rt.items():
            if k == "min_conf" and isinstance(v, dict):
                merged["min_conf"] = {**merged.get("min_conf", {}), **v}
            else:
                merged[k] = v
    return merged


def runtime_value(key: str, default=None):
    rt = runtime()
    val = rt.get(key, default)
    return default if val is None else val


def model_params() -> dict:
    mp = config().get("model_params")
    return mp if isinstance(mp, dict) else {}


def template_models() -> dict:
    models = config().get("models")
    return models if isinstance(models, dict) else {}


def template_model(kind: str) -> dict | None:
    entry = template_models().get(kind)
    return entry if isinstance(entry, dict) else None


def has_template() -> bool:
    return bool(load().get("finalized_at"))


def min_conf_defaults() -> dict:
    mc = runtime().get("min_conf")
    return mc if isinstance(mc, dict) else {}


def confirm_hits(default: int = 4) -> int:
    try:
        v = int(runtime_value("confirm_hits", default))
        return v if 1 <= v <= 10 else default
    except (TypeError, ValueError):
        return default


def default_conf(default: float = 0.42) -> float:
    try:
        v = float(runtime_value("conf", default))
        return v if 0.05 <= v <= 0.95 else default
    except (TypeError, ValueError):
        return default


def rknn_quant(default: str = "int8") -> str:
    q = str(runtime_value("rknn_quant", default) or "").strip().lower()
    return q if q in ("int8", "fp16") else default


def policy_overrides() -> dict:
    rt = runtime()
    return {
        "profile": str(rt.get("profile") or "").strip().lower(),
        "detect_quality": str(rt.get("detect_quality") or "").strip(),
        "dual_stream": bool(rt.get("dual_stream", True)),
        "ocr_gap": float(rt.get("ocr_gap") or 1.0),
        "ocr_batch": int(rt.get("ocr_batch") or 2),
        "cv2_threads": int(rt.get("cv2_threads") or 0),
        "npu_cores": int(rt.get("npu_cores") or 0),
    }


def applied_signature() -> tuple[str, str, float]:
    data = load()
    return (
        str(data.get("device_model") or ""),
        str(data.get("platform") or ""),
        float(data.get("finalized_at") or 0.0),
    )


def adapt_info() -> dict:
    """硬件适配版本摘要：完整型号（型号名-CPU-NPU核数-内存）+ 已应用的云端模板固化时间与 det 模型版本。"""
    plan = load()
    info = device_info()
    model = device_model()
    spec = hw_spec()
    plat = str(info.get("platform") or "").strip().lower() or platform_name()
    finalized = float(plan.get("finalized_at") or 0.0)
    det = template_model("det") or {}
    adapted = finalized > 0
    label = model or ""
    if adapted:
        label += f" · 模板已固化（{time.strftime('%m-%d %H:%M', time.localtime(finalized))}）"
    else:
        label += " · 未适配（使用自动档）"
    return {
        "device_model": model,
        "platform": plat,
        "soc": spec["soc"],
        "npu_cores": spec["npu_cores"],
        "mem_mb": spec["mem_mb"],
        "mem_gb": spec["mem_gb"],
        "profile": str(info.get("profile") or ""),
        "adapted": adapted,
        "template_finalized_at": finalized,
        "template_applied_at": float(plan.get("applied_at") or 0.0),
        "det_version": str(det.get("display_version") or det.get("version") or ""),
        "label": label,
    }


def refresh_runtime() -> None:
    """把最新方案里的分类置信度推送到已导入的 detector.MIN_CONF（环境变量优先级更高）。"""
    try:
        from . import detector

        mc = min_conf_defaults()
        env_map = {
            "person": "CCTV_MIN_CONF_PERSON",
            "bicycle": "CCTV_MIN_CONF_BICYCLE",
            "bus": "CCTV_MIN_CONF_BUS",
            "truck": "CCTV_MIN_CONF_TRUCK",
        }
        for cls_name, val in mc.items():
            if cls_name not in detector.MIN_CONF:
                continue
            if os.getenv(env_map.get(cls_name, ""), "").strip():
                continue
            try:
                fv = float(val)
            except (TypeError, ValueError):
                continue
            if 0.05 <= fv <= 0.95:
                detector.MIN_CONF[cls_name] = fv
    except Exception:
        pass
