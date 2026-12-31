# -*- coding: utf-8 -*-
"""检测模型输入选择（Web 页面「模型输入」下拉）。

两类设备：
- 桌面 GPU / CPU（PyTorch）：模型输入尺寸是运行时参数，直接改 detector.imgsz；
- 瑞芯微 NPU / ONNXRuntime 边缘设备：输入尺寸由模型文件固定，切换时从云端
  /api/label/models/artifact/download 按 source_version 拉取对应产物并热替换。

用户显式选择后写入 models/det_input.json（云端版本锁定 / 固定 imgsz）；云端
自动同步对 det 模型会尊重该选择，直到页面切回「自动（跟随云端最新）」。
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "models" / "det_input.json"

# 常见云端源版本候选（服务端 /api/label/models/artifact/download 支持按 source_version 下载）
_FAMILY_CANDIDATES = ("det-yolo11n", "det-yolo26n", "det-yolo26s")
_SIZE_CANDIDATES = (160, 192, 224, 320, 416, 480, 640, 704, 768, 800, 832, 896, 1088)
_EXTRA = [s.strip() for s in (os.environ.get("CCTV_DET_VARIANTS") or "").split(",") if s.strip()]

# PyTorch 动态输入尺寸选项
_TORCH_SIZES = (320, 480, 640, 960, 1280)

_PROBE_TTL = 600.0
_probe_cache: dict[tuple, tuple[float, bool]] = {}
_probe_lock = threading.Lock()
_cfg_cache: dict = {"mtime": None, "data": {}}
_cfg_lock = threading.Lock()


def _cfg_mtime():
    try:
        return CONFIG_PATH.stat().st_mtime_ns
    except OSError:
        return None


def _read_cfg() -> dict:
    mtime = _cfg_mtime()
    with _cfg_lock:
        if _cfg_cache.get("mtime") == mtime:
            return dict(_cfg_cache.get("data") or {})
    data: dict = {}
    if mtime is not None:
        try:
            raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8") or "{}")
            if isinstance(raw, dict):
                data = raw
        except Exception as exc:
            log.debug("读取检测输入配置失败: %s", exc)
    with _cfg_lock:
        _cfg_cache["mtime"] = mtime
        _cfg_cache["data"] = dict(data)
    return data


def _write_cfg(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_name(CONFIG_PATH.name + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)
    with _cfg_lock:
        _cfg_cache["mtime"] = _cfg_mtime()
        _cfg_cache["data"] = dict(cfg)


def _clear_cfg() -> None:
    try:
        CONFIG_PATH.unlink(missing_ok=True)
    except OSError:
        pass
    with _cfg_lock:
        _cfg_cache["mtime"] = None
        _cfg_cache["data"] = {}


def cloud_pin() -> dict | None:
    """用户显式固定的云端检测模型版本（未固定返回 None）。"""
    cfg = _read_cfg()
    if cfg.get("mode") == "cloud" and cfg.get("source_version"):
        return cfg
    return None


def pinned_imgsz() -> int:
    """桌面 PyTorch 固定的输入尺寸（未固定返回 0）。"""
    cfg = _read_cfg()
    if cfg.get("mode") == "imgsz":
        try:
            return max(0, int(cfg.get("imgsz") or 0))
        except (TypeError, ValueError):
            return 0
    return 0


def current_value(detector) -> str:
    cfg = _read_cfg()
    mode = cfg.get("mode") or "auto"
    if mode == "cloud" and cfg.get("source_version"):
        return "cloud:" + str(cfg["source_version"])
    if mode == "imgsz" and cfg.get("imgsz"):
        return "imgsz:" + str(int(cfg["imgsz"]))
    return "auto"


def current(detector) -> dict:
    cfg = _read_cfg()
    mode = str(cfg.get("mode") or "auto")
    imgsz = int(getattr(detector, "imgsz", 0) or 0)
    version = ""
    try:
        from . import cloud_sync
        version = str(cloud_sync.status().get("det_model_version") or "")
    except Exception:
        pass
    if mode == "cloud":
        return {"mode": "cloud", "imgsz": int(cfg.get("imgsz") or imgsz),
                "source_version": str(cfg.get("source_version") or ""),
                "version": str(cfg.get("version") or version), "pinned": True}
    if mode == "imgsz":
        return {"mode": "imgsz", "imgsz": int(cfg.get("imgsz") or imgsz),
                "source_version": "", "version": version, "pinned": True}
    return {"mode": "auto", "imgsz": imgsz, "source_version": "",
            "version": version, "pinned": False}


def _parse_variant(source_version: str):
    """解析 det-yolo26n-832.pt / det-yolo26n-ft1-544x960.pt 这类源版本名 → (family, w, h)。

    尺寸段按「高x宽」声明（如 544x960 = 输入高 544、宽 960），与 meta.input=[1,3,H,W] 一致。
    无法解析时返回 None。
    """
    raw = str(source_version or "").strip()
    m = re.match(r"^(det-[A-Za-z0-9_][A-Za-z0-9_-]*?)-(\d+)(?:x(\d+))?(?:\.(?:pt|pth|onnx))?$", raw)
    if not m:
        return None
    family = m.group(1)
    w = int(m.group(2))
    h = int(m.group(3)) if m.group(3) else w
    if w <= 0 or h <= 0:
        return None
    return family, w, h


def _candidates() -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for fam in _FAMILY_CANDIDATES:
        for sz in _SIZE_CANDIDATES:
            name = f"{fam}-{sz}.pt"
            if name not in seen:
                seen.add(name)
                out.append(name)
    for name in _EXTRA:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _quant_candidates(target: dict) -> list[str]:
    """RKNN 产物实际可用量化候选：优先设备请求的量化，其次 fp16 / int8。

    服务端 find_artifact 会先按量化筛掉其它平台产物：请求 int8 时若只有
    rk3576 的 fp16 产物、同时 rk3568 有 int8 产物，会误判为不存在；这里逐个
    量化兜底探测，避免新平台只有 fp16 产物时永远拿不到模型。
    """
    if str(target.get("backend") or "") != "rknn":
        return [""]
    base = ""
    try:
        from . import cloud_sync
        base = cloud_sync.rknn_quant()
    except Exception:
        pass
    out: list[str] = []
    for q in (base, "fp16", "int8"):
        if q and q not in out:
            out.append(q)
    return out or ["fp16", "int8"]


def _probe_one(source_version: str, target: dict) -> bool:
    try:
        from . import cloud_sync
        if not cloud_sync.CLOUD_URL:
            return False
        base_params = {
            "kind": "det",
            "source_version": source_version,
            "platform": str(target.get("platform") or ""),
            "format": str(target.get("format") or ""),
        }
        headers = dict(cloud_sync._headers())
        headers["Range"] = "bytes=0-0"
        url = f"{cloud_sync.CLOUD_URL}/api/label/models/artifact/download"
        for q in _quant_candidates(target):
            params = dict(base_params)
            if q:
                params["quant"] = q
            resp = cloud_sync._session().get(url, params=params, headers=headers,
                                             timeout=4, stream=True)
            ok = resp.status_code in (200, 206)
            resp.close()
            if ok:
                return True
        return False
    except Exception:
        return False


def _probe_variants(target: dict) -> list[tuple[str, str, int, int]]:
    try:
        from . import cloud_sync
        if not cloud_sync.CLOUD_URL:
            return []
    except Exception:
        return []
    quant = ""
    if str(target.get("backend") or "") == "rknn":
        try:
            from . import cloud_sync
            quant = cloud_sync.rknn_quant()
        except Exception:
            quant = ""
    key_base = (str(target.get("platform") or ""), str(target.get("format") or ""), quant)
    now = time.time()
    results: dict[str, bool] = {}
    todo: list[str] = []
    with _probe_lock:
        for sv in _candidates():
            hit = _probe_cache.get((sv, *key_base))
            if hit and now - hit[0] < _PROBE_TTL:
                results[sv] = bool(hit[1])
            else:
                todo.append(sv)
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(todo))) as pool:
            futs = {pool.submit(_probe_one, sv, target): sv for sv in todo}
            for fut in concurrent.futures.as_completed(futs):
                sv = futs[fut]
                try:
                    ok = bool(fut.result())
                except Exception:
                    ok = False
                results[sv] = ok
                with _probe_lock:
                    _probe_cache[(sv, *key_base)] = (time.time(), ok)
    out: list[tuple[str, str, int, int]] = []
    for sv, ok in results.items():
        if not ok:
            continue
        parsed = _parse_variant(sv)
        if not parsed:
            continue
        fam, w, h = parsed
        out.append((sv, fam, w, h))
    out.sort(key=lambda r: (r[2], r[1]))
    return out


def _size_hint(n: int) -> str:
    if n <= 160:
        return "极速"
    if n <= 224:
        return "高速"
    if n <= 320:
        return "均衡"
    if n <= 480:
        return "看远"
    return "超清看远"


def info(detector) -> dict:
    """返回当前检测输入与可选列表，供 Web 页面下拉使用。"""
    edge_kind = str(getattr(detector, "_edge_kind", "") or "")
    backend = edge_kind or "torch"
    cur = current(detector)
    platform = ""
    cloud_enabled = False
    options = [{
        "value": "auto",
        "label": "自动（跟随云端最新）" if edge_kind else "自动（默认尺寸）",
        "imgsz": 0,
        "mode": "auto",
        "available": True,
    }]
    try:
        from . import cloud_sync
        cloud_enabled = bool(cloud_sync.enabled())
    except Exception:
        pass
    if backend == "torch":
        for n in _TORCH_SIZES:
            options.append({
                "value": f"imgsz:{n}",
                "label": f"{n}×{n}（{_size_hint(n)}）",
                "imgsz": n,
                "mode": "imgsz",
                "available": True,
            })
        pinned = pinned_imgsz()
        if pinned and pinned not in _TORCH_SIZES:
            options.append({
                "value": f"imgsz:{pinned}",
                "label": f"{pinned}×{pinned}（{_size_hint(pinned)}）",
                "imgsz": pinned,
                "mode": "imgsz",
                "available": True,
            })
    else:
        try:
            from . import cloud_sync
            cloud_enabled = bool(cloud_sync.enabled())
            target = (cloud_sync._model_targets().get("det") or {})
            platform = str(target.get("platform") or "")
            if cloud_enabled:
                for sv, fam, w, h in _probe_variants(target):
                    options.append({
                        "value": f"cloud:{sv}",
                        "label": f"{w}×{h} · {fam.replace('det-', '').upper()}（{_size_hint(max(w, h))}）",
                        "imgsz": w,
                        "mode": "cloud",
                        "source_version": sv,
                        "family": fam.replace("det-", ""),
                        "available": True,
                    })
        except Exception as exc:
            log.debug("探测云端检测模型输入失败: %s", exc)
        # 当前固定的版本即使云端暂时不可达也保留在下拉里，避免页面显示错位
        if cur["mode"] == "cloud" and cur.get("source_version"):
            val = "cloud:" + str(cur["source_version"])
            if not any(o.get("value") == val for o in options):
                w = int(cur.get("imgsz") or 0)
                cfg = _read_cfg()
                fam = str(cfg.get("family") or "cloud").replace("det-", "").upper()
                parsed = _parse_variant(str(cur["source_version"]))
                h = parsed[2] if parsed else w
                label = f"{w}×{h} · {fam}" if w else str(cur["source_version"])
                options.append({
                    "value": val,
                    "label": label,
                    "imgsz": w,
                    "mode": "cloud",
                    "source_version": str(cur["source_version"]),
                    "available": True,
                })
    return {
        "backend": backend,
        "platform": platform,
        "cloud_enabled": cloud_enabled,
        "current": cur,
        "value": current_value(detector),
        "options": options,
    }


def _download_variant(source_version: str, target: dict) -> tuple[bytes, str]:
    from . import cloud_sync
    if not cloud_sync.CLOUD_URL:
        raise RuntimeError("未配置云端模型服务器")
    base_params = {
        "kind": "det",
        "source_version": source_version,
        "platform": str(target.get("platform") or ""),
        "format": str(target.get("format") or ""),
    }
    url = f"{cloud_sync.CLOUD_URL}/api/label/models/artifact/download"
    last = None
    resp = None
    for q in _quant_candidates(target):
        params = dict(base_params)
        if q:
            params["quant"] = q
        resp = cloud_sync._session().get(url, params=params,
                                         headers=cloud_sync._headers(), timeout=180)
        if resp.status_code == 200:
            break
        last = resp
        if resp.status_code not in (400, 404):
            break
    if resp is None or resp.status_code != 200:
        code = resp.status_code if resp is not None else "?"
        raise RuntimeError(f"云端产物下载失败（HTTP {code}）")
    data = resp.content
    if not data:
        raise RuntimeError("下载的模型文件为空")
    if str(target.get("format") or "").lower() == "rknn" and not data.startswith(b"RKNN"):
        raise RuntimeError("下载文件不是有效的 RKNN 模型")
    filename = ""
    cd = resp.headers.get("content-disposition") or ""
    m = re.search(r'filename="?([^";]+)"?', cd)
    if m:
        filename = m.group(1)
    return data, filename


def _write_model_files(dest: Path, meta_path: Path, data: bytes, imgsz: int,
                       input_hw: tuple[int, int] | None = None) -> None:
    """落盘模型并按源版本名声明的输入尺寸（高x宽）同步 meta 的 input 字段。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".switch.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    cur: dict = {}
    try:
        if meta_path and meta_path.is_file():
            raw = json.loads(meta_path.read_text(encoding="utf-8") or "{}")
            if isinstance(raw, dict):
                cur = raw
    except Exception:
        cur = {}
    cur.setdefault("task", "detect")
    cur.setdefault("num_classes", 80)
    if not cur.get("names"):
        cur.setdefault("names", {})
    if input_hw and input_hw[0] > 0 and input_hw[1] > 0:
        ih, iw = int(input_hw[0]), int(input_hw[1])
        cur["input"] = [1, 3, ih, iw]
        cur["input_h"] = ih
        cur["input_w"] = iw
    cur["imgsz"] = int(imgsz)
    if meta_path:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        mt = meta_path.with_name(meta_path.name + ".switch.tmp")
        mt.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
        os.replace(mt, meta_path)


def _version_from_filename(source_version: str, filename: str, target: dict) -> str:
    base = re.sub(r"\.(pt|pth)$", "", str(source_version), flags=re.I)
    if filename:
        stem = Path(str(filename).split("?")[0]).stem
        if stem.startswith(base):
            suffix = stem[len(base):].strip("_-")
            if suffix:
                return f"{base}-{suffix.replace('_', '-')}"
        return stem.replace("_", "-")
    plat = str(target.get("platform") or "")
    quant = ""
    if str(target.get("backend") or "") == "rknn":
        try:
            from . import cloud_sync
            quant = cloud_sync.rknn_quant()
        except Exception:
            quant = ""
    parts = [base]
    if plat and plat != "generic":
        parts.append(plat)
    if quant:
        parts.append(quant)
    return "-".join(parts)


def ensure_pinned(local: Path | None = None) -> bool:
    """固定版本对应的模型文件缺失时，重新从云端拉取并落盘。"""
    pin = cloud_pin()
    if not pin:
        return False
    try:
        from . import cloud_sync
        target = cloud_sync._model_targets().get("det") or {}
    except Exception:
        target = {}
    dest = Path(local) if local else Path(str(target.get("path") or ""))
    if not str(dest):
        return False
    want_sha = str(pin.get("sha256") or "")
    if dest.is_file():
        try:
            if not want_sha or _sha256_file(dest) == want_sha:
                return True
        except OSError:
            pass
    sv = str(pin.get("source_version") or "")
    if not sv:
        return False
    parsed = _parse_variant(sv)
    imgsz = int(parsed[1]) if parsed else int(pin.get("imgsz") or 640)
    input_hw = (parsed[1], parsed[2]) if parsed else None
    data, _filename = _download_variant(sv, target)
    meta_path = Path(str(target.get("meta") or "")) if target.get("meta") else Path("")
    _write_model_files(dest, meta_path, data, imgsz, input_hw=input_hw)
    log.info("已重新拉取固定的检测模型输入: %s（imgsz=%d）", sv, imgsz)
    # 运行时检测器如果已经加载，顺便热替换
    try:
        from . import pipeline
        det = getattr(pipeline, "_detector", None)
        if det is not None:
            det.reload_model(dest)
    except Exception as exc:
        log.debug("固定模型重新加载失败: %s", exc)
    return True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def apply(detector, value: str) -> dict:
    """应用用户选择的检测输入；返回 {"restart": bool, ...}。"""
    value = str(value or "auto").strip()
    edge_kind = str(getattr(detector, "_edge_kind", "") or "")

    if value == "auto":
        _clear_cfg()
        if edge_kind:
            from . import cloud_sync
            if cloud_sync.enabled():
                st = cloud_sync.update_model_now("det")
                err = str((st or {}).get("det_last_error") or "")
                if err:
                    raise RuntimeError(err)
            return {"restart": True, "imgsz": int(getattr(detector, "imgsz", 0) or 0)}
        default = 960 if str(getattr(detector, "device", "")).startswith(("cuda", "gpu")) else 640
        detector.imgsz = default
        log.info("检测模型输入已恢复默认: imgsz=%d", default)
        return {"restart": False, "imgsz": default}

    if value.startswith("imgsz:"):
        try:
            n = int(value.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError("无效的输入尺寸") from exc
        if not (64 <= n <= 4096):
            raise ValueError("输入尺寸超出范围（64~4096）")
        if edge_kind:
            raise ValueError("边缘设备模型输入由模型文件固定，请选择具体的模型版本")
        detector.imgsz = n
        now = time.time()
        _write_cfg({"mode": "imgsz", "imgsz": n, "updated_at": now, "saved_at": now})
        log.info("检测模型输入已切换: imgsz=%d", n)
        return {"restart": False, "imgsz": n}

    if value.startswith("cloud:"):
        sv = value.split(":", 1)[1].strip()
        parsed = _parse_variant(sv)
        if not parsed:
            raise ValueError(f"不支持的模型版本: {sv}")
        fam, w, h = parsed
        if not edge_kind:
            raise ValueError("当前设备使用 PyTorch，请选择输入尺寸")
        from . import cloud_sync
        if not cloud_sync.enabled():
            raise ValueError("未配置云端模型服务器，无法下载模型")
        target = (cloud_sync._model_targets().get("det") or {})
        if str(target.get("backend") or "") not in ("rknn", "onnx"):
            raise ValueError("当前设备不支持云端检测模型切换")
        dest = Path(str(target.get("path") or ""))
        meta_path = Path(str(target.get("meta") or "")) if target.get("meta") else Path("")
        if not str(dest):
            raise ValueError("缺少检测模型落盘路径")
        data, filename = _download_variant(sv, target)
        old_dest = dest.read_bytes() if dest.is_file() else None
        old_meta = meta_path.read_bytes() if meta_path and meta_path.is_file() else None
        try:
            _write_model_files(dest, meta_path, data, w, input_hw=(w, h))
            from . import pipeline
            det = pipeline.get_detector()
            if not det.reload_model(dest):
                detail = str(getattr(det, "last_error", "") or "模型加载/自检未通过")
                raise RuntimeError(detail)
        except Exception:
            try:
                if old_dest is not None:
                    tmp = dest.with_name(dest.name + ".rollback.tmp")
                    tmp.write_bytes(old_dest)
                    os.replace(tmp, dest)
                else:
                    dest.unlink(missing_ok=True)
                if meta_path:
                    if old_meta is not None:
                        meta_path.write_bytes(old_meta)
                    else:
                        meta_path.unlink(missing_ok=True)
                try:
                    from . import pipeline
                    pipeline.get_detector().reload_model(dest)
                except Exception:
                    pass
            except Exception as exc:
                log.warning("回滚检测模型文件失败: %s", exc)
            raise
        sha = hashlib.sha256(data).hexdigest()
        version = _version_from_filename(sv, filename, target)
        now = time.time()
        _write_cfg({
            "mode": "cloud",
            "source_version": sv,
            "imgsz": int(w),
            "family": fam,
            "version": version,
            "sha256": sha,
            "platform": str(target.get("platform") or ""),
            "format": str(target.get("format") or ""),
            "updated_at": now,
            "saved_at": now,
        })
        try:
            cloud_sync._set_status(
                det_model_version=version,
                det_model_sha=sha,
                det_model_date=time.strftime("%Y-%m-%d"),
                det_last_reload_ts=now,
                det_last_error="",
                det_update_available=False,
            )
        except Exception:
            pass
        log.info("检测模型输入已切换: %s（imgsz=%d，%s）", sv, w, version)
        return {"restart": True, "imgsz": int(w), "version": version, "source_version": sv}

    raise ValueError(f"未知的检测输入选项: {value}")
