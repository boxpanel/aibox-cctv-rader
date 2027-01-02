# -*- coding: utf-8 -*-
"""CCTV Radar - FastAPI 服务入口。"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import cloud_sync
from . import depth3d
from . import direct as direct_mod
from . import lane3d
from . import plate as plate_mod
from . import radar as radar_mod
from . import radar_adc
from . import relay as relay_mod
from . import sysmon
from .camera_src import camera_source
from .detector import DET_WEIGHTS
from . import plate_rules as plate_rules_mod
from .pipeline import Pipeline, get_detector, is_image_path
from .state import state

# RKRNN 运行时的输出尺寸对齐告警（如 160 输入 [84,525]）每帧刷一条，日志会被刷爆；
# 默认只保留错误级日志，需要排查 NPU 细节时用 RKNN_LOG_LEVEL=3 覆盖
os.environ.setdefault("RKNN_LOG_LEVEL", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("cctv-radar")

# 多线程（检测主循环 / 后台 OCR / 解码）共用 GIL 时，默认 5ms 切换间隔会让 OCR
# 纯 Python 片段把检测线程一次阻塞最多 5ms（表现为取帧/跟踪 p95 毛刺）；缩到 1ms
# 让检测线程更快抢回 GIL，CPU 开销增加可忽略
try:
    sys.setswitchinterval(0.001)
except Exception:
    pass

try:
    import orjson as _orjson
except Exception:  # pragma: no cover - 环境未装 orjson 时回退标准库
    _orjson = None


def _json_bytes(obj) -> bytes:
    """热点 JSON 序列化：优先 orjson（ARM64 上比标准库 json 快 5~10 倍，少占 GIL）。"""
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, option=_orjson.OPT_SERIALIZE_NUMPY)
        except Exception:
            pass
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=float).encode("utf-8")

# Windows 默认定时器精度约 15ms，会让推流和 sleep 抖动；调到 1ms
if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

# 解码/检测/OCR 多线程共用 GIL：默认 5ms 切换间隔会让刚完成 NPU 推理的检测线程
# 最多白等 5ms 才拿回 GIL（192 输入单帧仅 ~16ms），收紧到 1ms 降低帧间抖动
try:
    import sys
    sys.setswitchinterval(0.001)
except Exception:
    pass

# 密集车流下每秒生成大量目标快照/字典对象，默认 GC 阈值（700/10/10）几秒就触发一次
# 全代回收，板端单次停顿可达 20~50ms（表现为「跟踪/快照」耗时的 p95 抖动尖峰）。
# 板端内存余量充足，放宽阈值用少量内存换更少的回收停顿；仍保留分代回收避免循环引用累积。
try:
    import gc
    gc.set_threshold(12000, 40, 40)
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".ts", ".m4v", ".wmv", ".webm"}

app = FastAPI(title="CCTV Radar")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

_pipeline: Pipeline | None = None
_pipeline_lock = threading.Lock()
_direct: direct_mod.DirectServer | None = None
HTTPS_PORT = 0
# 最近一次启动参数：切换检测模型输入后按原参数自动重启管线
_last_start_args: dict | None = None
_det_input_lock = threading.Lock()


class StartRequest(BaseModel):
    source_type: str = "file"  # file | rtsp | web | camera
    path: str = ""
    conf: float | None = None  # 空=使用设备优化模板/默认检测置信度
    quality: str = "auto"  # auto（最高画质）| 4k | 1440p | 1080p | 720p | 480p
    passthrough: bool = False  # RTSP 直通：浏览器播原画，前端叠框
    codec: str = "h264"  # h264（GPU 中继 + 前端叠框）| jpeg（服务端画框）


class DetInputRequest(BaseModel):
    value: str = "auto"


class AutoTuneRequest(BaseModel):
    enabled: bool | None = None
    reset: bool = False
    reoptimize: bool = False


class AutoTuneReport(BaseModel):
    display: dict | None = None


class CorrectRequest(BaseModel):
    track_id: int
    text: str
    color: str = ""


class RadarConfigRequest(BaseModel):
    mode: str | None = None   # off | sim | serial
    port: str | None = None
    baud: int | None = None


class RadarCalibRequest(BaseModel):
    pairs: list = []          # [[雷达X, 雷达Y, 画面u, 画面v], ...] 或 dict
    width: int = 1920
    height: int = 1080


def _normalize_quality(value: str) -> str:
    text = str(value).lower()
    # auto/空值：自动选择源可用的最高画质（在线视频受 H.264 限制最高 1080p）
    if text in ("", "auto", "best", "max"):
        return "auto"
    if text in ("4k", "2160", "2160p"):
        return "4k"
    if text in ("1440", "1440p", "2k"):
        return "1440p"
    if text in ("1080", "1080p"):
        return "1080p"
    if text in ("720", "720p"):
        return "720p"
    if text in ("480", "480p"):
        return "480p"
    return "auto"


def _start_pipeline(source: str, source_type: str, conf: float, quality: str = "auto",
                    direct: bool = False, codec: str = "h264"):
    global _pipeline
    with _pipeline_lock:
        if _pipeline is not None and _pipeline.is_alive():
            _pipeline.stop()
            # 等旧管线彻底退出：两个管线同时跑会共用一个检测模型，
            # 互相抢推理锁，检测帧率会掉到个位数（框完全跟不上画面）。
            _pipeline.join(timeout=10)
            if _pipeline.is_alive():
                log.warning("旧管线 10 秒内未退出: %s", type(_pipeline).__name__)
        # 清掉上一路的画面与编码参数，避免旧帧、旧 SPS 被新会话复用
        state.reset()
        camera_source.reset()
        lane3d.service.reset()   # 新视频源重新学习自动地面标定
        use_relay = (not direct) and codec == "h264" and source_type != "image" \
            and relay_mod.available()
        if use_relay:
            # GPU 中继：原流透传 + 前端叠框，服务端不画框
            state.set_status(server_draw=False)
            _pipeline = relay_mod.RelayPipeline(source, source_type, conf=conf, quality=quality)
        else:
            state.set_status(server_draw=True)
            _pipeline = Pipeline(source, source_type, conf=conf, quality=quality, direct=direct)
        _pipeline.start()
        log.info("启动管线: %s (%s)", type(_pipeline).__name__, source)


def _start_direct(camera_url: str) -> direct_mod.DirectInfo:
    """启动 MediaMTX 直通；camera_url 为空则进入等外部推流模式。"""
    global _direct
    if not direct_mod.available():
        raise HTTPException(400, "未找到 MediaMTX，请把 mediamtx.exe 放到 tools/mediamtx/ 目录")
    # 先停掉旧管线，否则它还连着上一路中继流
    with _pipeline_lock:
        if _pipeline is not None and _pipeline.is_alive():
            _pipeline.stop()
            _pipeline.join(timeout=3)
    if _direct is None:
        _direct = direct_mod.DirectServer()
    try:
        return _direct.start(camera_url)
    except Exception as exc:
        raise HTTPException(500, f"MediaMTX 启动失败：{exc}")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


def _resolve_conf(value: float | None) -> float:
    """请求未指定 conf 时用设备优化模板（device_plan）的检测置信度，否则沿用内置默认。"""
    if value is not None:
        return min(0.9, max(0.1, float(value)))
    try:
        from . import device_plan

        return min(0.9, max(0.1, float(device_plan.default_conf(0.42))))
    except Exception:
        return 0.42


@app.post("/api/start")
def start(req: StartRequest):
    global _last_start_args
    source = req.path.strip()
    if req.source_type == "camera":
        # 浏览器/手机摄像头：前端抓帧上传，后端只跑检测链路（本地预览 + 前端叠框）
        if _direct is not None:
            _direct.stop()
            state.set_status(direct="", direct_mode="")
        conf = _resolve_conf(req.conf)
        _start_pipeline("camera", "camera", conf, "1080p", direct=True)
        _last_start_args = {"source": "camera", "source_type": "camera", "conf": conf,
                            "quality": "1080p", "direct": True}
        state.set_status(source="camera", source_type="camera", title="")
        return {"ok": True, "source": "camera", "source_type": "camera", "codec": "jpeg"}

    if not source and not (req.source_type == "rtsp" and req.passthrough):
        raise HTTPException(400, "请输入文件路径或 RTSP 地址")

    if req.source_type == "rtsp":
        if source and not source.lower().startswith(("rtsp://", "http://", "https://")):
            raise HTTPException(400, "RTSP 地址需以 rtsp:// 开头")
        source_type = "rtsp"
    elif req.source_type in ("web", "youtube"):
        if not source.lower().startswith(("http://", "https://")):
            raise HTTPException(400, "视频链接需以 http:// 或 https:// 开头")
        source_type = "web"
    else:
        path = Path(source)
        if not path.exists():
            raise HTTPException(400, f"文件不存在: {source}")
        suffix = path.suffix.lower()
        if suffix not in VIDEO_EXT and suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raise HTTPException(400, f"不支持的文件类型: {suffix}")
        source_type = "image" if is_image_path(source) else "file"

    conf = _resolve_conf(req.conf)
    quality = _normalize_quality(req.quality)

    if source_type == "rtsp" and req.passthrough:
        info = _start_direct(source)
        _start_pipeline(info.rtsp_url, "rtsp", conf, quality, direct=True)
        _last_start_args = {"source": info.rtsp_url, "source_type": "rtsp", "conf": conf,
                            "quality": quality, "direct": True}
        state.set_status(direct=info.whep_url, direct_mode=info.mode, source=source)
        return {
            "ok": True, "source": source, "source_type": "rtsp",
            "quality": quality, "direct": info.whep_url, "direct_mode": info.mode,
        }

    if _direct is not None:
        _direct.stop()
        state.set_status(direct="", direct_mode="")

    if source_type in ("rtsp", "web"):
        final_source = source
    else:
        final_source = str(Path(source).resolve())
    _start_pipeline(final_source, source_type, conf, quality, codec=req.codec)
    _last_start_args = {"source": final_source, "source_type": source_type, "conf": conf,
                        "quality": quality, "codec": req.codec}
    return {"ok": True, "source": source, "source_type": source_type,
            "quality": quality, "codec": req.codec}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), quality: str = Form("auto"),
                 codec: str = Form("h264")):
    raw_name = Path(file.filename or "upload.mp4").name
    suffix = Path(raw_name).suffix.lower()
    if suffix not in VIDEO_EXT and suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise HTTPException(400, f"不支持的文件类型: {suffix}")

    safe_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{raw_name}"
    dest = UPLOAD_DIR / safe_name
    with dest.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    global _last_start_args
    source_type = "image" if is_image_path(str(dest)) else "file"
    q = _normalize_quality(quality)
    conf = _resolve_conf(None)
    _start_pipeline(str(dest), source_type, conf, q, codec=codec)
    _last_start_args = {"source": str(dest), "source_type": source_type, "conf": conf,
                        "quality": q, "codec": codec}
    return {"ok": True, "source": str(dest), "source_type": source_type}


@app.post("/api/camera/frame")
async def camera_frame(request: Request):
    """浏览器摄像头单帧上传（JPEG body）：解码后写入最新帧缓冲供 CameraPipeline 分析。"""
    data = await request.body()
    if not data or not camera_source.push(data):
        raise HTTPException(400, "无法解码摄像头帧")
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@app.post("/api/stop")
def stop():
    global _pipeline, _direct
    with _pipeline_lock:
        if _pipeline is not None and _pipeline.is_alive():
            _pipeline.stop()
            _pipeline.join(timeout=3)
    if _direct is not None:
        _direct.stop()
    camera_source.reset()
    state.set_status(running=False, message="已停止", direct="", direct_mode="")
    return {"ok": True}


@app.get("/api/autotune")
def autotune_get():
    """自动校准状态：指标、代价、当前参数与调整历史。"""
    p = _pipeline
    if p is not None and hasattr(p, "autotune_info"):
        return p.autotune_info()
    return {"available": False, "enabled": False}


@app.post("/api/autotune")
def autotune_set(req: AutoTuneRequest):
    """自动校准控制：启停 / 恢复默认参数 / 重新校准。"""
    p = _pipeline
    if p is None or not hasattr(p, "autotune_control"):
        return {"ok": False, "error": "当前管线不支持自动校准"}
    return p.autotune_control(enabled=req.enabled, reset=req.reset,
                              reoptimize=req.reoptimize)


@app.post("/api/autotune/report")
def autotune_report(req: AutoTuneReport):
    """浏览器上报显示层质量指标（显示抖动 / 显示滞后）。"""
    p = _pipeline
    if p is not None and hasattr(p, "autotune_report") and req.display:
        return p.autotune_report(req.display)
    return {"ok": False}


def _build_model_status() -> dict:
    """当前在线模型版本信息（原始拼装，按 MODEL_STATUS_TTL 缓存）。

    权重文件本身不带版本号，这里用 sha256 前 12 位当指纹（内容变了指纹就变）；
    det 取实际加载的 Detector，plate 取当前选中的车牌权重文件。
    """
    try:
        det = get_detector()
    except Exception as exc:
        # 边缘盒子首次启动、模型还没从云端下发完成时不要拖垮 /api/status
        log.info("检测模型尚未就绪: %s", exc)
        det = None
    if det is not None:
        det_path = Path(getattr(det, "model_path", None) or DET_WEIGHTS)
        try:
            det_date = time.strftime("%Y-%m-%d", time.localtime(det_path.stat().st_mtime))
        except OSError:
            det_date = ""
        info = {
            "det_model": det_path.name,
            "det_model_sha": getattr(det, "weight_sha", ""),
            "det_model_date": det_date,
            "det_device": getattr(det, "device_label", ""),
            "det_imgsz": int(getattr(det, "imgsz", 0) or 0),
        }
    else:
        from . import detector as det_mod
        from . import edge_infer
        env_backend = edge_infer.backend_env("CCTV_DET_BACKEND")
        if env_backend == "rknn":
            det_path = det_mod.RKNN_WEIGHTS
            head = "NPU · " + edge_infer.platform_name().upper()
        elif env_backend == "onnx":
            det_path = det_mod.ONNX_WEIGHTS
            head = "ONNX · CPU"
        else:
            det_path = DET_WEIGHTS
            head = ""
        info = {
            "det_model": det_path.name,
            "det_model_sha": "",
            "det_model_date": "",
            "det_device": head,
        }
    info.update(plate_mod.model_info())
    # 当前系统信息：给左侧「当前系统」展示，也便于确认自动判断的平台/后端是否正确
    try:
        import platform as _plt
        from . import edge_infer
        info["system_os"] = _plt.system() or ""
        info["system_arch"] = edge_infer.arch_name()
        if not info.get("platform"):
            info["platform"] = edge_infer.platform_name()
        if not info.get("model_backend"):
            info["model_backend"] = edge_infer.runtime_backend()
        if not info.get("accelerator"):
            info["accelerator"] = edge_infer.accelerator_name()
    except Exception:
        pass
    # 云端同步到的版本号 / 日期（服务端没有激活模型时退回本地文件日期）
    try:
        cs = cloud_sync.status()
        info["det_model_version"] = cs.get("det_model_version") or ""
        info["model_version"] = cs.get("model_version") or ""
        info["plate_model_version"] = cs.get("plate_model_version") or ""
        info["det_model_date"] = cs.get("det_model_date") or info.get("det_model_date") or ""
        info["plate_model_date"] = cs.get("plate_model_date") or info.get("plate_det_date") or ""
        info["model_date"] = cs.get("model_date") or info.get("plate_rec_date") or ""
        info["det_update_available"] = bool(cs.get("det_update_available"))
        info["model_update_available"] = bool(cs.get("model_update_available"))
        info["plate_update_available"] = bool(cs.get("plate_update_available"))
        info["cloud_enabled"] = bool(cs.get("enabled"))
        info["model_backend"] = cs.get("model_backend") or ""
        info["platform"] = cs.get("platform") or ""
        info["accelerator"] = cs.get("accelerator") or ""
    except Exception:
        pass
    return info


_MODEL_STATUS_LOCK = threading.Lock()
_MODEL_STATUS_CACHE = {"t": 0.0, "data": None}
MODEL_STATUS_TTL = 5.0


def _model_status() -> dict:
    """模型版本信息 5s 缓存：/api/status 高频轮询不必每次都查云端/车牌权重信息。"""
    now = time.time()
    cached = _MODEL_STATUS_CACHE.get("data")
    if cached is not None and now - float(_MODEL_STATUS_CACHE.get("t") or 0.0) < MODEL_STATUS_TTL:
        return dict(cached)
    info = _build_model_status()
    with _MODEL_STATUS_LOCK:
        _MODEL_STATUS_CACHE["t"] = time.time()
        _MODEL_STATUS_CACHE["data"] = info
    return dict(info)


# 管线分段耗时/检测源信息变化不快，且每次拼装要遍历滑窗与多份 stats；
# 2s 缓存让 /api/status 多次重建复用同一份，进一步降低状态接口的 GIL 占用
_TIMING_SNAPSHOT_LOCK = threading.Lock()
_TIMING_SNAPSHOT = {"t": 0.0, "timing": {}, "source": {}}
TIMING_SNAPSHOT_TTL = 2.0


def _build_status():
    _, _, _, st = state.get()
    st["server_ts"] = time.time()
    hcodec = str((state.h264_cfg or {}).get("codec") or "")
    if not hcodec:
        st["video_codec"] = "jpeg"
    elif hcodec.startswith(("avc1", "avc3")):
        st["video_codec"] = "h264"
    elif hcodec.startswith(("hvc1", "hev1")):
        st["video_codec"] = "hevc"
    elif hcodec.startswith("vp09"):
        st["video_codec"] = "vp9"
    else:
        st["video_codec"] = hcodec.split(".")[0]
    st["jpeg_viewers"], st["h264_viewers"] = state.viewers()
    st["https_port"] = HTTPS_PORT
    try:
        st["sys_usage"] = sysmon.snapshot()
    except Exception:
        st["sys_usage"] = {}
    try:
        # 硬件画像 + 按设备档位算出的资源策略（排查/页面展示用）
        from . import hardware
        st["sys_profile"] = hardware.describe()
    except Exception:
        st["sys_profile"] = {}
    try:
        p = _pipeline
        if p is not None and hasattr(p, "_policy"):
            pol = dict(getattr(p, "_policy") or {})
            pol["ocr_gap_now"] = round(float(getattr(p, "_ocr_gap", 0.0) or 0.0), 2)
            st["resource_policy"] = pol
    except Exception:
        pass
    try:
        from . import hwdecode
        st["hwdecode"] = hwdecode.available()
    except Exception:
        st["hwdecode"] = False
    try:
        # 检测诊断：推理耗时 / 模型原始输出框数 / 过滤后框数（排查检测不出目标用）
        from . import pipeline
        det_obj = getattr(pipeline, "_detector", None)
        if det_obj is not None:
            st["det_infer_ms"] = getattr(det_obj, "last_infer_ms", 0.0)
            st["det_pred_count"] = getattr(det_obj, "last_pred_count", 0)
            st["det_keep_count"] = getattr(det_obj, "last_keep_count", 0)
            st["det_last_error"] = getattr(det_obj, "last_error", "") or ""
            try:
                st["far"] = det_obj.far_info()
            except Exception:
                st["far"] = {}
    except Exception:
        pass
    try:
        # 中继管线诊断：解复用包数 → 送入解码 → 解码出帧 → 检测阶段，定位「检测 0 FPS」卡在哪
        p = _pipeline
        if p is not None and hasattr(p, "_stat_demux"):
            st["relay_diag"] = {
                "demux": p._stat_demux,
                "key": p._stat_key,
                "fed": p._stat_fed,
                "frames": p._stat_frames,
                "dec_err": p._stat_dec_err,
                "dec_err_msg": p._stat_dec_err_msg,
                "fmt_err": p._stat_fmt_err,
                "fmt_err_msg": p._stat_fmt_err_msg,
                "det_err": p._stat_det_err,
                "det_err_msg": p._stat_det_err_msg,
                "detect_stage": p._detect_stage,
                "detect_busy": bool(getattr(p, "_detect_busy", False)),
                "decoder": p._dec_mode,
                "det_has_b": int(getattr(p, "_det_has_b", 0) or 0),
                "far_pass": getattr(p, "_stat_far_pass", 0),
                "far_det": getattr(p, "_stat_far_det", 0),
                "det_loops": getattr(p, "_stat_det_loops", 0),
                "track_n": getattr(p, "_dbg_tracks", 0),
                "py_timing": {
                    k: round(float(v), 2)
                    for k, v in (getattr(p, "_timing", {}) or {}).items()
                    if k in ("py_prep_ms", "trk_upd_ms", "radar_ms", "ocrq_ms",
                             "ocr_dt_ms", "py_track_ms", "py_snap_ms", "py_push_ms",
                             "pick_wait_ms", "lag_ms")
                },
                "far_err": getattr(p, "_stat_far_err", 0),
                "far_err_msg": getattr(p, "_stat_far_err_msg", ""),
                "ocr4k": {
                    "active": bool(getattr(p, "_ocr4k_active", False)),
                    "hits": getattr(p, "_ocr4k_hits", 0),
                    "misses": getattr(p, "_ocr4k_misses", 0),
                    "decoded": getattr(p, "_ocr4k_decoded", 0),
                    "dropped": getattr(p, "_ocr4k_dropped", 0),
                },
                "fast": p.fast_info() if hasattr(p, "fast_info") else {},
                "decode_thread": bool(p._decode_thread and p._decode_thread.is_alive()),
                "detect_thread": bool(p._detect_thread and p._detect_thread.is_alive()),
            }
    except Exception:
        pass
    try:
        p = _pipeline
        if p is not None and hasattr(p, "timing_info"):
            now_t = time.time()
            snap = _TIMING_SNAPSHOT
            if snap["timing"] and now_t - float(snap["t"] or 0.0) < TIMING_SNAPSHOT_TTL:
                st["pipeline_timing"] = snap["timing"]
                st["det_source"] = snap["source"]
            else:
                timing = p.timing_info()
                src = p.det_source_info() if hasattr(p, "det_source_info") else {}
                with _TIMING_SNAPSHOT_LOCK:
                    _TIMING_SNAPSHOT["t"] = now_t
                    _TIMING_SNAPSHOT["timing"] = timing
                    _TIMING_SNAPSHOT["source"] = src
                st["pipeline_timing"] = timing
                st["det_source"] = src
    except Exception:
        st["pipeline_timing"] = {}
    st.setdefault("det_source", {})
    try:
        p = _pipeline
        if p is not None and hasattr(p, "autotune_info"):
            st["autotune"] = p.autotune_info()
    except Exception:
        pass
    st.setdefault("autotune", {"available": False, "enabled": False})
    st["country"] = cloud_sync.current_country()
    # 软件版本 + 硬件适配版本（机型/平台/NPU 核数 + 云端模板固化状态），排查时区分不同设备的安装版本
    try:
        from . import device_plan, version

        st["app_version"] = version.version_string()
        st["device_model"] = device_plan.device_model()
        st["adapt"] = device_plan.adapt_info()
    except Exception:
        st["app_version"] = ""
        st["adapt"] = {}
    st.update(_model_status())
    try:
        st["radar"] = radar_mod.manager.summary()
    except Exception:
        st["radar"] = {"mode": "off", "ok": False, "error": "", "target_count": 0, "calibrated": False}
    return st


# /api/status 响应缓存：外部监控/前端高频轮询时，状态字典拼装（sysmon/hardware/timing 等）
# 与 JSON 序列化不再每个请求重复做一遍；0.35s 内的并发/连续轮询直接复用字节。
# 加锁重建避免多个轮询同时 miss 时互相重复拼装（顺带减少 GIL 争抢）。
_STATUS_CACHE_LOCK = threading.Lock()
_STATUS_CACHE = {"t": 0.0, "body": b""}
# 外部监控客户端会以 0.3~0.8s 间隔轮询 /api/status；单次 _build_status 在板端
# 实测要拼 sysmon/timing/model 等约 20~60ms（含 GIL 竞争），0.35s 缓存会每个
# 轮询周期都重建一次，持续抢占检测线程 GIL。放宽到 1.5s，页面/监控刷新仍够用
STATUS_CACHE_SEC = 1.5


@app.get("/api/status")
def status():
    now = time.time()
    body = _STATUS_CACHE.get("body")
    if body and (now - float(_STATUS_CACHE.get("t") or 0.0)) < STATUS_CACHE_SEC:
        return Response(content=body, media_type="application/json",
                        headers={"Cache-Control": "no-store"})
    with _STATUS_CACHE_LOCK:
        now = time.time()
        body = _STATUS_CACHE.get("body")
        if body and (now - float(_STATUS_CACHE.get("t") or 0.0)) < STATUS_CACHE_SEC:
            return Response(content=body, media_type="application/json",
                            headers={"Cache-Control": "no-store"})
        body = _json_bytes(_build_status())
        _STATUS_CACHE["t"] = now
        _STATUS_CACHE["body"] = body
    return Response(content=body, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/targets")
def targets():
    # 检测线程在 update_frame 时已把目标列表序列化成只读 bytes（state.targets_json），
    # 外部 HTTP 高频轮询直接返回现成字节：零锁、零重复序列化、零对象遍历
    data = getattr(state, "targets_json", None)
    if data is not None:
        return Response(content=data, media_type="application/json",
                        headers={"Cache-Control": "no-store"})
    _, _, items, _ = state.get()
    return Response(content=_json_bytes({"targets": items, "count": len(items)}),
                    media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/roadseg")
def roadseg_frame():
    """车道线/可行驶区掩码 + 自动地面标定参数（JSON + base64）。"""
    da, ll, w, h, ts, calib = state.get_roadseg()
    if not da or not ll:
        return Response(status_code=204)
    return {
        "ts": round(ts, 3),
        "width": w,
        "height": h,
        "drivable": base64.b64encode(da).decode("ascii"),
        "lane": base64.b64encode(ll).decode("ascii"),
        "calib": calib,
    }


@app.get("/api/depth")
def depth_frame():
    """3D 道路重建用的度量深度图（uint8 原始字节，224×126，0=无效/天空，1..255 线性映射 0..80m）。"""
    data, w, h, ts = state.get_depth()
    if not data:
        return Response(status_code=204)
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "X-Width": str(w),
            "X-Height": str(h),
            "X-Ts": f"{ts:.3f}",
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/det_ts")
def det_ts(frame_ts: float = 0.0):
    """服务端画框模式：返回与给定视频帧时间戳对应的检测时间戳。"""
    return {"det_ts": state.det_ts_for(frame_ts)}


@app.get("/api/snapshot")
def snapshot():
    jpeg, _, _, _st = state.get()
    if jpeg is not None:
        return Response(content=jpeg, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})
    # 没有 JPEG 可给（GPU 中继模式服务端不画框、或尚未开始分析）时返回 204，
    # 而不是 404：前端兜底轮询据此跳过，不会在控制台刷出红色失败请求。
    return Response(status_code=204, headers={"Cache-Control": "no-store"})


@app.get("/api/plate/{tid}")
def plate_image(tid: int):
    """目标卡片里的车牌小图。

    前端卡片重绘会用同一 URL 反复请求；URL 带 ?v=<车牌文本>，允许浏览器短缓存，
    车牌变化时 URL 变化自动取新图，避免每次重绘都打一次服务端。
    """
    data = state.get_plate_image(tid)
    if not data:
        raise HTTPException(404, "暂无车牌图片")
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=15"})


@app.post("/api/plate/correct")
def plate_correct(req: CorrectRequest):
    """人工纠正车牌并同步上报云端，作为精准标注样本用于训练。"""
    text = "".join(req.text.strip().upper().split())
    if not plate_rules_mod.text_ok(text):
        raise HTTPException(400, "车牌格式不合法（按当前车牌国家规则校验：CN/KR/JP）")
    color = req.color.strip()
    if color and color not in ("黑色", "蓝色", "绿色", "白色", "黄色"):
        raise HTTPException(400, "未知车牌颜色")
    _, _, items, _ = state.get()
    target = next((t for t in items if t.get("id") == req.track_id), None)
    image = state.get_plate_image(req.track_id)
    if not image:
        raise HTTPException(400, "该目标暂无车牌截图，无法上报")
    try:
        sample = cloud_sync.report_correct_sync(
            image,
            pred_text=(target or {}).get("plate") or "",
            pred_conf=float((target or {}).get("plate_conf") or 0.0),
            pred_color=color,
            correct_text=text,
            correct_color=color,
            track_id=req.track_id,
        )
    except Exception as exc:
        raise HTTPException(502, f"上报云端失败：{exc}")
    return {"ok": True, "sample_id": sample.get("id"), "text": text}


@app.get("/api/radar/status")
def radar_status():
    """雷达数据源状态 + 当前目标（供页面显示/标定选点）。"""
    return radar_mod.manager.status()


# /api/radar/adc 被外部监控面板高频轮询：后端已按目标快照缓存频域复数 IQ 幅值，
# 这里再缓存编码后的 JSON 字节，避免多客户端重复序列化占 GIL。0.35s 内复用同一份字节。
_ADC_CACHE_LOCK = threading.Lock()
_ADC_CACHE = {"t": 0.0, "body": b""}
ADC_CACHE_SEC = 0.35
# 雷达关闭/未标定时没有目标，IQ 谱为空谱；空闲态放宽到 2s，雷达启用后立即恢复 0.35s
ADC_IDLE_CACHE_SEC = 2.0


@app.get("/api/radar/adc")
def radar_adc_frame():
    """雷达距离-多普勒频域复数 IQ 幅值快照（波形 / 距离谱 / 距离-多普勒 / 目标）。"""
    now = time.time()
    ttl = ADC_CACHE_SEC if radar_mod.manager.snapshot_enabled() else ADC_IDLE_CACHE_SEC
    body = _ADC_CACHE.get("body")
    if body and (now - float(_ADC_CACHE.get("t") or 0.0)) < ttl:
        return Response(content=body, media_type="application/json",
                        headers={"Cache-Control": "no-store"})
    with _ADC_CACHE_LOCK:
        now = time.time()
        ttl = ADC_CACHE_SEC if radar_mod.manager.snapshot_enabled() else ADC_IDLE_CACHE_SEC
        body = _ADC_CACHE.get("body")
        if body and (now - float(_ADC_CACHE.get("t") or 0.0)) < ttl:
            return Response(content=body, media_type="application/json",
                            headers={"Cache-Control": "no-store"})
        body = _json_bytes(radar_adc.snapshot_adc(radar_mod.manager.status()))
        _ADC_CACHE["t"] = now
        _ADC_CACHE["body"] = body
    return Response(content=body, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.post("/api/radar/config")
def radar_config(req: RadarConfigRequest):
    try:
        return radar_mod.manager.set_config(req.mode, req.port, req.baud)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/radar/calib")
def radar_calib(req: RadarCalibRequest):
    """用 雷达地面坐标 ↔ 画面像素 对应点拟合标定（>=4 组）。"""
    try:
        return radar_mod.manager.set_calibration(req.pairs, req.width, req.height)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/radar/calib")
def radar_calib_clear():
    return radar_mod.manager.clear_calibration()


@app.get("/api/cloud/status")
def cloud_status():
    info = cloud_sync.status()
    info["budget"] = cloud_sync.report_budget()
    return info


@app.post("/api/cloud/sync")
def cloud_sync_now():
    """立即检查云端模型更新（下载 + 热加载），用于测试或手动触发。"""
    if not cloud_sync.enabled():
        raise HTTPException(400, "未配置云端地址（环境变量 CLOUD_URL）")
    return cloud_sync.check_model_now()


_UPDATE_KINDS = ("det", "pdet", "rec")


@app.post("/api/cloud/check")
def cloud_check(kind: str | None = None):
    """只检查云端是否有新模型（不下载），刷新页面上的升级图标。"""
    if not cloud_sync.enabled():
        raise HTTPException(400, "未配置云端地址（环境变量 CLOUD_URL）")
    if kind not in (None, "", *_UPDATE_KINDS):
        raise HTTPException(400, f"未知模型类型: {kind}")
    return cloud_sync.check_updates_now(kind or None)


@app.post("/api/cloud/update")
def cloud_update(kind: str | None = None):
    """立即下载并热更新模型（kind 留空则更新全部三类）。"""
    if not cloud_sync.enabled():
        raise HTTPException(400, "未配置云端地址（环境变量 CLOUD_URL）")
    if kind not in (None, "", *_UPDATE_KINDS):
        raise HTTPException(400, f"未知模型类型: {kind}")
    return cloud_sync.update_model_now(kind or None)


@app.get("/api/detect/inputs")
def detect_inputs():
    """当前设备可选的检测模型输入（桌面动态 imgsz / 云端各输入尺寸模型版本）。"""
    try:
        detector = get_detector()
    except Exception as exc:
        raise HTTPException(503, f"检测模型尚未就绪: {exc}") from exc
    from . import det_input, det_stream
    info = det_input.info(detector)
    try:
        info["stream"] = det_stream.info()
    except Exception:
        pass
    return info


@app.get("/api/detect/stream")
def detect_stream_get():
    """当前检测流参数（检测流画质档位 / 是否双流）与可选项。"""
    from . import det_stream
    return det_stream.info()


@app.post("/api/detect/stream")
def detect_stream_set(req: DetInputRequest):
    """切换检测流参数；运行中的管线按原启动参数重启后生效。"""
    from . import det_stream
    value = str(req.value or "auto").strip().lower()
    with _det_input_lock:
        cur = det_stream.info()
        if str(cur.get("value") or "") == value:
            return {"ok": True, "noop": True, "stream": cur}
        try:
            info = det_stream.apply(value)
        except Exception as exc:
            raise HTTPException(400, f"切换失败：{exc}") from exc
        with _pipeline_lock:
            was_running = bool(_pipeline is not None and _pipeline.is_alive())
        if was_running:
            with _pipeline_lock:
                if _pipeline is not None and _pipeline.is_alive():
                    _pipeline.stop()
                    _pipeline.join(timeout=10)
            if _last_start_args:
                try:
                    _start_pipeline(**_last_start_args)
                except Exception as exc:
                    log.warning("切换检测流参数后重启管线失败: %s", exc)
    return {"ok": True, "stream": info}


@app.post("/api/detect/input")
def detect_input_switch(req: DetInputRequest):
    """切换检测模型输入；边缘设备会下载对应模型并热重载，运行中的管线会自动重启。"""
    try:
        detector = get_detector()
    except Exception as exc:
        raise HTTPException(503, f"检测模型尚未就绪: {exc}") from exc
    from . import det_input
    value = str(req.value or "auto").strip()
    with _det_input_lock:
        if det_input.current_value(detector) == value:
            return {"ok": True, "result": {"noop": True}, "input": det_input.info(detector)}
        edge_kind = str(getattr(detector, "_edge_kind", "") or "")
        with _pipeline_lock:
            was_running = bool(_pipeline is not None and _pipeline.is_alive())
        # 只有瑞芯微原生管线把模型加载在 C++ 引擎里，换模型后需要重建管线；
        # 桌面 PyTorch / ONNX 直接改 detector 即可热生效
        needs_restart = was_running and edge_kind == "rknn"
        if needs_restart:
            with _pipeline_lock:
                if _pipeline is not None and _pipeline.is_alive():
                    _pipeline.stop()
                    _pipeline.join(timeout=10)
        result: dict | None = None
        err_text = ""
        try:
            result = det_input.apply(detector, value)
        except Exception as exc:
            err_text = str(exc)
            log.warning("切换检测模型输入失败: %s", exc)
        finally:
            if needs_restart and _last_start_args:
                try:
                    _start_pipeline(**_last_start_args)
                except Exception as exc:
                    log.warning("切换检测输入后重启管线失败: %s", exc)
        if err_text:
            raise HTTPException(400, f"切换失败：{err_text}")
    info = det_input.info(detector)
    return {"ok": True, "result": result or {}, "input": info}


def _make_waiter() -> tuple[asyncio.Event, object]:
    """创建绑定当前事件循环的唤醒回调，写状态线程用它主动叫醒推送协程。"""
    loop = asyncio.get_running_loop()
    ev = asyncio.Event()

    def cb() -> None:
        try:
            loop.call_soon_threadsafe(ev.set)
        except RuntimeError:
            pass

    return ev, cb


async def _wait_wake(ev: asyncio.Event, timeout: float = 1.0) -> None:
    """等到有新数据被唤醒；超时兜底，避免漏唤醒时连接永久挂起。"""
    try:
        await asyncio.wait_for(ev.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass


@app.websocket("/ws/feed")
async def ws_feed(ws: WebSocket):
    """低延迟推帧：有新画面就直接推送 JPEG 二进制。"""
    await ws.accept()
    state.add_viewer("jpeg", 1)
    wake, wake_cb = _make_waiter()
    state.add_waiter("jpeg", wake_cb)
    last = -1
    try:
        while True:
            wake.clear()
            with state.lock:
                seq = state.seq
                jpeg = state.jpeg
            if jpeg is None or seq == last:
                # 被动等新帧：以前 sleep(0.01) 自旋，每个连接每秒 100 次唤醒，
                # 多个观众时事件循环吃满一个核的 GIL，检测线程被饿死
                await _wait_wake(wake)
                continue
            last = seq
            await ws.send_bytes(jpeg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        state.remove_waiter("jpeg", wake_cb)
        state.add_viewer("jpeg", -1)


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    """H.264 通道：先发编码配置，再按顺序推 Annex-B 帧；新连接从关键帧起播。"""
    await ws.accept()
    state.add_viewer("h264", 1)
    wake, wake_cb = _make_waiter()
    state.add_waiter("h264", wake_cb)
    try:
        cfg = None
        for _ in range(120):  # 最多等 6 秒，拿到第一帧编码结果
            _, cfg, _ = state.h264_since(0)
            if cfg:
                break
            await asyncio.sleep(0.05)
        await ws.send_text(json.dumps(cfg or {"codec": ""}, ensure_ascii=False,
                                      separators=(",", ":")))
        if not cfg:
            return
        last = 0
        while True:
            wake.clear()
            packets, _, _ = state.h264_since(last)
            if not packets:
                await _wait_wake(wake)
                continue
            # 首帧或落后太多时从关键帧续起，避免参考帧缺失导致花屏
            if last == 0 or packets[0][0] != last + 1:
                keys = [p for p in packets if p[3]]
                if not keys:
                    await _wait_wake(wake)
                    continue
                packets = keys[-1:]
            # raw（VP9/AV1 裸帧）没有 Annex-B 起始码，前端无法自行判断关键帧，
            # 在时间戳后补 1 字节关键帧标记
            raw = (cfg or {}).get("format") == "raw"
            for seq, ts, data, key in packets:
                last = seq
                if raw:
                    await ws.send_bytes(struct.pack("<dB", ts, 1 if key else 0) + data)
                else:
                    await ws.send_bytes(struct.pack("<d", ts) + data)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        state.remove_waiter("h264", wake_cb)
        state.add_viewer("h264", -1)


@app.websocket("/ws/targets")
async def ws_targets(ws: WebSocket):
    """直通/中继模式：只推检测坐标（带服务端时间戳），前端按时间对齐叠框。

    GPU 中继时优先推「播放时钟」版本：检测线程已把坐标外推到最近一帧的画面
    时刻，ts 就是这个画面时刻；前端取最近一条直接画，不用再按 vel 二次平移
    （多推一段是「框跑到车前面」的主要来源）。没有该版本时退回按被检测帧对齐。
    """
    await ws.accept()
    wake, wake_cb = _make_waiter()
    state.add_waiter("targets", wake_cb)
    last = -1
    last_ts = 0.0
    sent_ts = 0.0
    try:
        while True:
            wake.clear()
            with state.lock:
                relay_clock = bool(state.wall_seq)
                if relay_clock:
                    seq = state.wall_seq
                    ts = state.wall_ts
                    # 推送频率和码流不同频：一次把这段时间新增的快照都带上，
                    # 前端按自己正在显示的那一帧挑，才不会停在某个过期的位置
                    hist = state.wall_history
                    if not sent_ts:
                        # 新连接只需要最近 ~1 秒的快照；180 条历史全发会让前端
                        # detHistory 先塞满一长串陈旧条目，按最近距离挑选时被拖住
                        sent_ts = ts - 1.0
                    batch = [(t, items) for t, items in hist if t > sent_ts]
                else:
                    seq = state.det_seq
                    ts = state.det_ts
                    items = state.targets
            # 坐标没变但检测时间推进了也要发，前端靠时间戳做对齐
            if seq == last and ts == last_ts:
                await _wait_wake(wake)
                continue
            last = seq
            last_ts = ts
            if relay_clock:
                if not batch:
                    await _wait_wake(wake)
                    continue
                sent_ts = batch[-1][0]
                payload = {
                    "ts": round(sent_ts, 4),
                    "clock": "relay",
                    "frames": [[round(t, 4), items] for t, items in batch],
                }
            else:
                payload = {
                    "ts": round(ts, 4),
                    "clock": "det",
                    "targets": [t for t in items if t.get("active")],
                }
            await ws.send_text(_json_bytes(payload).decode("utf-8"))
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/video_feed")
def video_feed():
    def gen():
        last = -1
        while True:
            with state.lock:
                seq = state.seq
                jpeg = state.jpeg
            if jpeg is None or seq == last:
                time.sleep(0.03)
                continue
            last = seq
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


_started_once = False


def _lan_ips() -> list[str]:
    ips = {"127.0.0.1"}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                ips.add(ip)
    except Exception:
        pass
    try:
        # 走一次不实际发包的 UDP 路由探测，拿到默认出口网卡地址（多网卡时更准）
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            ips.add(ip)
    except Exception:
        pass
    return sorted(ips)


def _ensure_https_cert() -> tuple[Path, Path]:
    """生成/复用自签名证书（SAN 含 localhost/127.0.0.1/本机局域网 IP）。

    生成时带 CA:TRUE + serverAuth 用途，加入系统受信任根证书后浏览器可免警告访问。
    """
    import datetime as dt
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    cert_dir = BASE_DIR / "certs"
    cert_dir.mkdir(exist_ok=True)
    crt_path = cert_dir / "dev.crt"
    key_path = cert_dir / "dev.key"
    ips = _lan_ips()
    if crt_path.exists() and key_path.exists():
        try:
            cert = x509.load_pem_x509_certificate(crt_path.read_bytes())
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            have = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
            if set(ips) <= have:
                return crt_path, key_path
        except Exception:
            pass
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "cctv-radar-local")])
    now = dt.datetime.now(dt.timezone.utc)
    sans = [x509.DNSName("localhost")]
    for ip in ips:
        if not ip.startswith("127."):
            sans.append(x509.IPAddress(ipaddress.ip_address(ip)))
    sans.append(x509.IPAddress(ipaddress.ip_address("127.0.0.1")))
    try:
        hname = socket.gethostname()
        if hname and hname.lower() != "localhost":
            sans.append(x509.DNSName(hname))
    except Exception:
        pass
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=True,
            data_encipherment=False, key_agreement=False, key_cert_sign=False,
            crl_sign=False, encipher_only=False, decipher_only=False,
        ), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))
    crt_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return crt_path, key_path


def _start_http_compat_listener():
    """主服务以 HTTPS(8443) 运行时，额外开 HTTP 兼容入口（默认 8001）。

    桌面浏览器用 http://localhost:8001/ 属于安全上下文、不需要接受自签名证书；
    手机仍用 https://<本机IP>:8443/（自签名证书点一次继续访问即可）。
    """
    port = int(os.getenv("CCTV_HTTP_COMPAT_PORT", "8001") or 0)
    if port <= 0:
        return
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        try:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                log.warning("HTTP 兼容端口 %d 已被占用，跳过额外 HTTP 监听", port)
                return
        finally:
            sock.close()
        cfg = uvicorn.Config(
            app, host="0.0.0.0", port=port,
            reload=False, ws_per_message_deflate=False, log_level="warning",
        )
        threading.Thread(target=uvicorn.Server(cfg).run, daemon=True, name="http-compat").start()
        log.info("HTTP 兼容入口：http://localhost:%d/（桌面浏览器无证书警告；手机用 https://<本机IP>:8443/）", port)
    except Exception as exc:
        log.warning("HTTP 兼容监听启动失败: %s", exc)


def _start_https_listener():
    """可选 HTTPS 监听（默认 8443，CCTV_HTTPS_PORT=0 可关）：手机浏览器只在 HTTPS/localhost 下给摄像头权限。"""
    global HTTPS_PORT
    port = int(os.getenv("CCTV_HTTPS_PORT", "8443") or 0)
    if port <= 0:
        return
    try:
        crt, key = _ensure_https_cert()
        cfg = uvicorn.Config(
            app, host="0.0.0.0", port=port,
            ssl_certfile=str(crt), ssl_keyfile=str(key),
            reload=False, ws_per_message_deflate=False, log_level="warning",
        )
        srv = uvicorn.Server(cfg)
        threading.Thread(target=srv.run, daemon=True, name="https").start()
        HTTPS_PORT = port
        for ip in _lan_ips():
            if not ip.startswith("127."):
                log.info("HTTPS 监听：https://%s:%d/（手机用摄像头请打开此地址，自签名证书点“高级→继续访问”）", ip, port)
    except Exception as exc:
        log.warning("HTTPS 监听启动失败（手机浏览器摄像头需要 HTTPS）: %s", exc)


@app.on_event("startup")
def _startup():
    global _started_once
    if _started_once:      # HTTPS 监听线程启动同一个 app 的 lifespan 时不要重复初始化
        return
    _started_once = True
    try:
        from . import device_plan, version

        log.info("软件版本 %s（机型 %s / 平台 %s）", version.version_string(),
                 device_plan.device_model(), device_plan.platform_name())
    except Exception:
        pass
    cloud_sync.start()
    radar_mod.manager.start()
    _start_https_listener()


@app.on_event("shutdown")
def _shutdown():
    if not _started_once:
        return
    if _pipeline is not None and _pipeline.is_alive():
        _pipeline.stop()
    radar_mod.manager.stop()


if __name__ == "__main__":
    # per-message-deflate 会对每帧 JPEG 再做一次压缩，纯属浪费 CPU（JPEG 已不可压），关掉。
    # 默认直接以 HTTPS 监听 8443（手机浏览器只有 HTTPS/localhost 才能调用摄像头）；
    # 显式指定其他 PORT（如 PORT=8001）时保持该端口 HTTP + 额外 8443 HTTPS 双监听。
    port = int(os.getenv("PORT", "8443"))
    https_port = int(os.getenv("CCTV_HTTPS_PORT", "8443") or 0)
    ssl_kwargs: dict = {}
    if port == https_port and port > 0:
        try:
            crt, key = _ensure_https_cert()
            HTTPS_PORT = port
            os.environ["CCTV_HTTPS_PORT"] = "0"  # 主监听已是 HTTPS，不再重复起 8443 线程
            ssl_kwargs = {"ssl_certfile": str(crt), "ssl_keyfile": str(key)}
            _start_http_compat_listener()
            for ip in _lan_ips():
                if not ip.startswith("127."):
                    log.info("服务已以 HTTPS 启动：https://%s:%d/（手机/其他设备用此地址，"
                             "自签名证书点“高级 → 继续前往”）", ip, port)
        except Exception as exc:
            log.warning("HTTPS 证书准备失败，将以 HTTP 启动：%s", exc)
    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=port,
        reload=False,
        ws_per_message_deflate=False,
        **ssl_kwargs,
    )
