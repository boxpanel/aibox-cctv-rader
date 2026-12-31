# -*- coding: utf-8 -*-
"""RKNN（RK3588 NPU）推理封装。

仅当 `rknnlite` 可导入且对应 `.rknn` 模型文件存在时启用；其它平台

（如本机 Windows + 3070）或未安装 rknnlite 时由调用方回退 onnxruntime，
行为与原先完全一致。环境变量：

    CCTV_BACKEND=ort        强制走 onnxruntime（禁用 RKNN）
    CCTV_RKNN_DEPTH_CORES   深度模型 NPU 核掩码（默认 "1_2"，把核心 0 留给车道）
    CCTV_RKNN_LANE_CORES    车道模型 NPU 核掩码（默认 "0"）

输入约定：`.rknn` 模型转换时已把归一化（均值/方差或 /255）写入模型，
运行时喂 uint8 RGB、NHWC 布局的 numpy 数组即可。
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


def soc_name() -> str:
    """当前芯片名（小写，如 rk3568 / rk3588）：优先取 CCTV_SOC，其次读设备树/内核信息。"""
    env = (os.environ.get("CCTV_SOC") or "").strip().lower()
    if env:
        return env
    chunks: list[str] = []
    for path in (
        "/proc/device-tree/compatible",
        "/sys/firmware/devicetree/base/compatible",
        "/proc/cpuinfo",
        "/proc/version",
    ):
        try:
            chunks.append(Path(path).read_bytes().decode("utf-8", "ignore").lower())
        except Exception:
            continue
    blob = "\n".join(chunks)
    if not blob:
        return ""
    for name in ("rk3568", "rk3566", "rk3576", "rk3588s", "rk3588", "rk1808"):
        if name in blob:
            return name
    m = re.search(r"\brk(\d{4})\b", blob)
    return f"rk{m.group(1)}" if m else ""


def is_single_core_npu() -> bool:
    """RK3566/RK3568 只有单核 NPU；RK3588 是 0/1/2 三核。"""
    return soc_name() in ("rk3568", "rk3566")


@lru_cache(maxsize=1)
def available() -> bool:
    """当前环境是否可用 RKNN（装了 rknnlite 且未被强制禁用）。"""
    if str(os.environ.get("CCTV_BACKEND", "auto")).lower() in ("ort", "onnx", "cpu"):
        return False
    try:
        import rknnlite.api  # noqa: F401
        return True
    except Exception:
        return False


def _core_mask(core_mask: str | None, env_name: str):
    from rknnlite.api import RKNNLite
    name = (core_mask or (os.environ.get(env_name, "") if env_name else "")).strip()
    if name:
        attr = name.upper()
        if not attr.startswith("NPU_CORE_"):
            attr = "NPU_CORE_" + attr.replace("NPU_", "")
        mask = getattr(RKNNLite, attr, None)
        if mask is not None:
            return mask
        log.warning("未知 NPU 核掩码 %s，改用三核", name)
    return getattr(RKNNLite, "NPU_CORE_0_1_2", 0)


class RknnRunner:
    """RKNNLite 薄封装：加载 .rknn、初始化 NPU 运行时、推理。"""

    def __init__(self, model_path, core_mask: str | None = None, core_env: str = "",
                 default_mask: str = ""):
        from rknnlite.api import RKNNLite
        self.path = str(model_path)
        try:
            self._rk = RKNNLite(verbose=False)
        except TypeError:
            self._rk = RKNNLite()
        ret = self._rk.load_rknn(self.path)
        if ret != 0:
            raise RuntimeError(f"load_rknn 失败({ret}): {self.path}")
        env_val = (os.environ.get(core_env, "") if core_env else "").strip()
        chosen = core_mask or env_val or default_mask
        if not chosen and is_single_core_npu():
            # RK3566/RK3568 单核 NPU：不能用 RK3588 的三核掩码
            mask = "single"
            ret = self._rk.init_runtime()
        else:
            mask = _core_mask(chosen or None, "")
            ret = self._rk.init_runtime(core_mask=mask)
        if ret != 0:
            raise RuntimeError(f"init_runtime 失败({ret}): {self.path}")
        log.info("RKNN 模型已加载: %s (core_mask=%s)", Path(self.path).name,
                 mask)

    def infer(self, *inputs):
        outs = self._rk.inference(inputs=list(inputs))
        if outs is None:
            raise RuntimeError("RKNN 推理失败（返回 None）")
        return outs

    def release(self):
        try:
            self._rk.release()
        except Exception:
            pass
