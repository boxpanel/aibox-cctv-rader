#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""安装/启动时的硬件探测与档位选择。

复用 app.hardware 的能力探测（RK NPU / Jetson / NVIDIA / AMD / Intel / 纯 CPU），
只依赖 Python 标准库；cv2/torch/onnxruntime 尚未安装时也能给出可用结论，
安装完依赖后再运行一次可得到更精确的 profile / 后端路由。

用法：
    python3 tools/probe_hardware.py                  # 输出 JSON
    python3 tools/probe_hardware.py --shell          # 输出可 eval 的 HW_*=... 变量
    python3 tools/probe_hardware.py --write [目录]   # 写 .cctv_hardware.json / .cctv_profile
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROFILE_VARS = (
    ("CCTV_PROFILE", "profile"),
    ("CCTV_DEVICE_KIND", "device_kind"),
    ("CCTV_BACKEND", "backend"),
    ("CCTV_DECODE", "decode"),
    ("CCTV_NPU_CORES", "npu_cores"),
)


def _fallback() -> dict:
    """app.hardware 不可用时的极简兜底（仍能区分 Rockchip 与普通机器）。"""
    compat = ""
    try:
        compat = Path("/proc/device-tree/compatible").read_bytes().decode("utf-8", "ignore").lower()
    except Exception:
        pass
    arch = (os.uname().machine if hasattr(os, "uname") else "").lower()
    is_rk = any(k in compat for k in ("rk356", "rk357", "rk358", "rockchip"))
    if is_rk:
        profile, kind, backend, decode = "npu_single_balanced", "rockchip_npu", "rockchip_npu", "mpp+rga"
    else:
        profile, kind, backend, decode = "cpu", "cpu", "cpu", "soft+onnx_cpu"
    return {
        "profile": {"profile": profile, "backend": backend, "decode": decode,
                    "npu_cores": 1 if is_rk else 0, "input": [320, 192] if is_rk else [640, 640]},
        "hardware": {"device_kind": kind, "soc": "", "npu_cores": 1 if is_rk else 0,
                     "mem_total_mb": 0, "arch": arch,
                     "gpu": {"name": "", "vendor": "", "vram_mb": 0},
                     "capabilities": ["cpu", "rockchip_npu"] if is_rk else ["cpu"],
                     "onnx_providers": [], "hwdec": ["mpp"] if is_rk else []},
    }


def collect() -> dict:
    try:
        from app import hardware
        info = hardware.describe()
        route = info.get("route") or {}
        return {"hardware": info, "route": route}
    except Exception as exc:
        try:
            fb = _fallback()
            fb["hardware"]["probe_error"] = f"{type(exc).__name__}: {exc}"
            return {"hardware": fb["hardware"], "route": fb["profile"]}
        except Exception:
            return {"hardware": {"device_kind": "cpu", "capabilities": ["cpu"]},
                    "route": {"profile": "cpu", "backend": "cpu", "decode": "soft"}}


def _fields(data: dict) -> dict:
    hw = data.get("hardware") or {}
    rt = data.get("route") or {}
    gpu = hw.get("gpu") or {}
    model_input = rt.get("input") or []
    if isinstance(model_input, (list, tuple)) and len(model_input) == 2:
        model_input = f"{model_input[0]}x{model_input[1]}"
    return {
        "HW_DEVICE_KIND": str(hw.get("device_kind") or rt.get("device_kind") or "cpu"),
        "HW_PROFILE": str(rt.get("profile") or hw.get("profile") or "cpu"),
        "HW_BACKEND": str(rt.get("backend") or "cpu"),
        "HW_DECODE": str(rt.get("decode") or "soft"),
        "HW_SOC": str(hw.get("soc") or ""),
        "HW_ARCH": str(hw.get("arch") or (os.uname().machine if hasattr(os, "uname") else "")),
        "HW_MEM_MB": str(hw.get("mem_total_mb") or 0),
        "HW_NPU_CORES": str(hw.get("npu_cores") or rt.get("npu_cores") or 0),
        "HW_GPU_VENDOR": str(gpu.get("vendor") or hw.get("gpu_vendor") or ""),
        "HW_GPU_NAME": str(gpu.get("name") or hw.get("gpu_name") or ""),
        "HW_GPU_VRAM_MB": str(gpu.get("vram_mb") or hw.get("gpu_vram_mb") or 0),
        "HW_CAPS": ",".join(str(x) for x in (hw.get("capabilities") or rt.get("capabilities") or [])),
        "HW_PROVIDERS": ",".join(str(x) for x in (hw.get("onnx_providers") or rt.get("onnx_providers") or [])),
        "HW_HWDEC": ",".join(str(x) for x in (hw.get("hwdec") or rt.get("hwdec") or [])),
        "HW_MODEL_INPUT": str(model_input or ""),
        "HW_IS_ROCKCHIP": "1" if str(hw.get("device_kind") or "") == "rockchip_npu" else "0",
        "HW_IS_JETSON": "1" if bool(hw.get("jetson")) else "0",
    }


def write_profile(out_dir: Path, data: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = data.get("hardware") or {}
    rt = data.get("route") or {}
    (out_dir / ".cctv_hardware.json").write_text(
        json.dumps({"profile": rt.get("profile"), "route": rt, "hardware": hw},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = ["# 由 tools/probe_hardware.py 自动生成（更换硬件后可重新运行 install.sh 或本脚本）"]
    for key, field in PROFILE_VARS:
        if field == "profile":
            val = rt.get("profile") or hw.get("profile") or "cpu"
        elif field == "device_kind":
            val = hw.get("device_kind") or rt.get("device_kind") or "cpu"
        else:
            val = rt.get(field, "")
        lines.append(f"{key}={shlex.quote(str(val))}")
    lines.append(f"CCTV_MODEL_INPUT={shlex.quote(str(_fields(data)['HW_MODEL_INPUT']))}")
    lines.append(f"CCTV_CAPABILITIES={shlex.quote(str(_fields(data)['HW_CAPS']))}")
    (out_dir / ".cctv_profile").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 安装绑定：机型 + 平台 + NPU 核数（客户端据此拉取云端 机型+平台 设备优化模板）
    dev_path = out_dir / ".cctv_device.json"
    old: dict = {}
    try:
        loaded = json.loads(dev_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            old = loaded
    except Exception:
        old = {}
    now = time.time()
    try:
        from app.version import version_string
        app_ver = version_string()
    except Exception:
        app_ver = ""
    device = {
        "device_model": _device_model_name(hw),
        "platform": str(hw.get("platform") or hw.get("soc") or "").strip().lower(),
        "soc": str(hw.get("soc") or ""),
        "arch": str(hw.get("arch") or ""),
        "device_kind": str(hw.get("device_kind") or rt.get("device_kind") or "cpu"),
        "npu_cores": int(hw.get("npu_cores") or rt.get("npu_cores") or 0),
        "mem_mb": int(hw.get("mem_total_mb") or 0),
        "profile": str(rt.get("profile") or hw.get("profile") or ""),
        "backend": str(rt.get("backend") or ""),
        "decode": str(rt.get("decode") or ""),
        "app_version": app_ver,
        "installed_at": float(old.get("installed_at") or now),
        "updated_at": now,
    }
    dev_path.write_text(json.dumps(device, ensure_ascii=False, indent=2), encoding="utf-8")


def _device_model_name(hw: dict) -> str:
    """机型名（去掉厂商前缀、空白转短横线），与云端模板 key 归一规则一致。"""
    raw = os.environ.get("CCTV_DEVICE_MODEL", "").strip()
    if not raw:
        try:
            raw = Path("/proc/device-tree/model").read_bytes().decode("utf-8", "ignore")
            raw = raw.replace("\x00", "").strip()
        except Exception:
            raw = ""
    if not raw:
        raw = str(hw.get("platform") or hw.get("soc") or "")
    try:
        from app.device_plan import _norm_name
        return _norm_name(raw)
    except Exception:
        return "-".join(str(raw or "").split())[:64]


def main() -> int:
    ap = argparse.ArgumentParser(description="硬件探测与设备档位选择")
    ap.add_argument("--shell", action="store_true", help="输出可 eval 的 HW_*=... 变量")
    ap.add_argument("--write", nargs="?", const=str(ROOT), help="写入 .cctv_hardware.json / .cctv_profile")
    args = ap.parse_args()
    data = collect()
    if args.write:
        write_profile(Path(args.write), data)
    if args.shell:
        for k, v in _fields(data).items():
            print(f"{k}={shlex.quote(v)}")
        return 0
    print(json.dumps({"fields": _fields(data), "detail": data}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
