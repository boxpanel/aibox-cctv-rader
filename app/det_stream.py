# -*- coding: utf-8 -*-
"""检测流参数（Web 页面「检测流参数」下拉）。

detect_quality 控制检测流画质档位（网络视频源挑哪一路低清检测流，以及板端
双流检测时检测流的最高分辨率）：auto=按设备档位，source=跟随主码流，
1080p/720p/480p 限制检测流高度。

选择保存到 models/det_stream.json；hardware.policy() 会读取该设置，管线启动时
生效（运行中切换由接口重启管线）。
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "models" / "det_stream.json"

_OPTIONS = (
    ("auto", "自动（按设备档位）"),
    ("source", "原始主码流（最高画质）"),
    ("1080p", "1080p"),
    ("720p", "720p"),
    ("480p", "480p"),
)
_ALLOWED = {k for k, _ in _OPTIONS}

_lock = threading.Lock()
_cfg_cache: dict = {"mtime": None, "data": {}}


def _read_cfg() -> dict:
    try:
        mtime = CONFIG_PATH.stat().st_mtime_ns
    except OSError:
        mtime = None
    with _lock:
        if _cfg_cache.get("mtime") == mtime:
            return dict(_cfg_cache.get("data") or {})
    data: dict = {}
    if mtime is not None:
        try:
            raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8") or "{}")
            if isinstance(raw, dict):
                data = raw
        except Exception as exc:
            log.debug("读取检测流配置失败: %s", exc)
    with _lock:
        _cfg_cache["mtime"] = mtime
        _cfg_cache["data"] = dict(data)
    return data


def _write_cfg(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_name(CONFIG_PATH.name + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)
    try:
        mtime = CONFIG_PATH.stat().st_mtime_ns
    except OSError:
        mtime = None
    with _lock:
        _cfg_cache["mtime"] = mtime
        _cfg_cache["data"] = dict(cfg)


def pinned_quality() -> str:
    """页面手动固定的检测流画质；auto / 未设置返回空串。"""
    q = str(_read_cfg().get("detect_quality") or "").strip().lower()
    return q if q in _ALLOWED and q != "auto" else ""


def _profile_default() -> str:
    try:
        from . import hardware
        return str(hardware.route().get("detect_quality") or "")
    except Exception:
        return ""


def _effective() -> tuple[str, bool]:
    try:
        from . import hardware
        pol = hardware.policy()
        return str(pol.get("detect_quality") or ""), bool(pol.get("dual_stream"))
    except Exception:
        return _profile_default(), False


def info() -> dict:
    """当前检测流参数与可选档位，供 Web 页面下拉显示/选择。"""
    cfg = _read_cfg()
    saved = str(cfg.get("detect_quality") or "auto").strip().lower()
    if saved not in _ALLOWED:
        saved = "auto"
    default_q = _profile_default()
    effective, dual = _effective()
    options = []
    for key, label in _OPTIONS:
        if key == "auto":
            label = f"自动（按设备档位：{default_q or '默认'}）"
        options.append({
            "value": key,
            "label": label,
            "available": True,
            "default": key == default_q,
        })
    return {
        "value": saved,
        "effective": effective,
        "dual_stream": dual,
        "profile_default": default_q,
        "options": options,
    }


def apply(value: str) -> dict:
    """保存检测流参数选择并返回最新信息。"""
    val = str(value or "auto").strip().lower()
    if val not in _ALLOWED:
        raise ValueError(f"不支持的检测流参数: {value}")
    _write_cfg({"detect_quality": val})
    log.info("检测流参数已切换: %s", val)
    return info()
