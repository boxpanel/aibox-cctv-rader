# -*- coding: utf-8 -*-
"""边缘端 ↔ 云端同步：难例上报、人工纠错、模型自动拉取与热更新。

环境变量：
- CLOUD_URL          云端地址，例如 http://127.0.0.1:8100；不设置则完全关闭
- CLOUD_TOKEN        与云端 CLOUD_TOKEN 一致时，写接口带 X-Cloud-Token
- CLOUD_AUTO_UPLOAD  自动上报低质样本（默认 1）
- CLOUD_AUTO_RELOAD  自动拉取并热更新模型（默认 1）
- CLOUD_POLL_SEC     模型自动更新间隔秒数（默认 3600 = 1 小时）
- CLOUD_PEEK_SEC     仅检查是否有新版本的间隔秒数（默认 300，不下载）
- CLOUD_REPORT_SEC   设备模型指纹上报间隔秒数（默认 300）
- CLOUD_DEVICE_ID    设备标识（默认取主机名，多客户端时务必区分）
- CLOUD_UPLOAD_WORKERS 并发上报线程数（默认 4）
- PLATE_COUNTRY     本客户端车牌所属国家代码（默认 CN）。云端按国家隔离样本与训练，
                    用错国家会把本机样本混进其他国家的训练集
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import shutil
import socket
import threading
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

from . import plate as plate_mod

log = logging.getLogger(__name__)

CLOUD_URL = os.getenv("CLOUD_URL", "").rstrip("/")
CLOUD_TOKEN = os.getenv("CLOUD_TOKEN", "").strip()
AUTO_UPLOAD = os.getenv("CLOUD_AUTO_UPLOAD", "1") not in ("0", "false", "False")
AUTO_RELOAD = os.getenv("CLOUD_AUTO_RELOAD", "1") not in ("0", "false", "False")
# 自动下载并热更新模型的间隔：默认 1 小时（新模型最多 1 小时内自动生效）
POLL_SEC = float(os.getenv("CLOUD_POLL_SEC", "3600"))
# 只查询云端最新版本、不下载的间隔：用来点亮页面上的「升级」图标
PEEK_SEC = float(os.getenv("CLOUD_PEEK_SEC", "300"))
REPORT_SEC = float(os.getenv("CLOUD_REPORT_SEC", "300"))
DEVICE_ID = (os.getenv("CLOUD_DEVICE_ID", "").strip() or socket.gethostname())[:64]
# 车牌规则国家：随样本一起上报，云端据此把样本归入对应国家的训练集并下发对应国家模型。
# 安装时选定并写入 .cctv_country，start.sh 读入环境变量 PLATE_COUNTRY（默认 CN）；
# 客户端运行期间固定，改国家改 .cctv_country 后重启服务。
PLATE_COUNTRY = (os.getenv("PLATE_COUNTRY", "").strip() or "CN").upper()[:8]


def current_country() -> str:
    return PLATE_COUNTRY


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(os.getenv(name, str(default)))))
    except ValueError:
        return default


UPLOAD_WORKERS = _env_int("CLOUD_UPLOAD_WORKERS", 4, 1, 16)

# 检测难例上报：两次上报最小间隔（秒）、单条样本最多框数、每日上报上限
DET_REPORT_SEC = float(os.getenv("CLOUD_DET_REPORT_SEC", "30"))
DET_REPORT_MAX_BOXES = 80
DET_REPORT_DAILY = _env_int("CLOUD_DET_REPORT_DAILY", 500, 1, 5000)
# 车牌检测（YOLO-pose）难例上报：两次上报最小间隔（秒）、每日上报上限
PDET_REPORT_SEC = float(os.getenv("CLOUD_PDET_REPORT_SEC", "30"))
PDET_REPORT_MAX_BOXES = 20
PDET_REPORT_DAILY = _env_int("CLOUD_PDET_REPORT_DAILY", 500, 1, 5000)
# 车牌定位/识别置信度低于该值也上报（未达到说明定位或识别不可靠）
PDET_UPLOAD_CONF = float(os.getenv("CLOUD_PDET_UPLOAD_CONF", "0.9"))
# 弱检出置信度下限：推理阈值一半时会产生大量接近噪声的框，过低的不值得送审
DET_WEAK_MIN_CONF = float(os.getenv("CLOUD_DET_WEAK_MIN_CONF", "0.12"))
# 正式检出置信度低于该值的框也一并送审（未达到说明模型不够确定）
DET_UPLOAD_CONF = float(os.getenv("CLOUD_DET_UPLOAD_CONF", "0.9"))
# 本帧已正常检出的目标数上限：低于该值才认为场景存在漏检风险，需要上报
DET_REPORT_MIN_ACCEPTED = _env_int("CLOUD_DET_REPORT_MIN_ACCEPTED", 5, 1, 100)

_lock = threading.Lock()
_update_lock = threading.Lock()
_started = False
_queue: queue.Queue = queue.Queue(maxsize=500)
_recent: dict[tuple, float] = {}
_det_recent: dict[tuple, float] = {}
_det_last_ts = 0.0
_pdet_recent: dict[tuple, float] = {}
_pdet_last_ts = 0.0
# 难例上报每日额度（按本地日期重置），防止设备长时间在线时持续刷样本
_det_day = ""
_det_day_count = 0
_pdet_day = ""
_pdet_day_count = 0
_recent_lock = threading.Lock()
_stop = threading.Event()
_local = threading.local()
_status = {
    "enabled": bool(CLOUD_URL),
    "url": CLOUD_URL,
    "device_id": DEVICE_ID,
    "uploaded": 0,
    "failed": 0,
    "dropped": 0,
    "last_upload_ts": 0.0,
    "last_error": "",
    "model_version": "",
    "model_sha": "",
    "model_date": "",
    "last_check_ts": 0.0,
    "last_reload_ts": 0.0,
    "det_model_version": "",
    "det_model_sha": "",
    "det_model_date": "",
    "det_last_reload_ts": 0.0,
    "det_last_error": "",
    "plate_model_version": "",
    "plate_model_sha": "",
    "plate_model_date": "",
    "plate_last_reload_ts": 0.0,
    "plate_last_error": "",
    # 服务端有更新版本且本地尚未更新时为 True（页面据此显示「升级」图标）
    "model_update_available": False,
    "det_update_available": False,
    "plate_update_available": False,
    "last_peek_ts": 0.0,
    "models_reported_at": 0.0,
    "models_report_error": "",
    # 当前模型同步模式：torch（桌面 GPU）| rknn（瑞芯微 NPU）| onnx（ONNXRuntime 兜底）
    "model_backend": "torch",
    "platform": "",
    "accelerator": "",
    "country": PLATE_COUNTRY,
}


def _session() -> requests.Session:
    """每个线程一个 Session，复用 TCP 连接。"""
    sess = getattr(_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _local.session = sess
    return sess


def status() -> dict:
    with _lock:
        out = dict(_status)
    try:
        info = next(iter(_model_targets().values()))
        out["model_backend"] = info["backend"]
        out["platform"] = info["platform"]
        out["accelerator"] = info["accelerator"]
    except Exception:
        pass
    try:
        # 用户在页面固定了检测模型输入版本时，状态显示固定版本而不是云端最新
        from . import det_input
        pin = det_input.cloud_pin()
        if pin:
            out["det_model_version"] = pin.get("version") or out.get("det_model_version") or ""
            out["det_model_sha"] = pin.get("sha256") or out.get("det_model_sha") or ""
            if pin.get("saved_at"):
                try:
                    out["det_model_date"] = time.strftime(
                        "%Y-%m-%d", time.localtime(float(pin["saved_at"])))
                except Exception:
                    pass
            out["det_update_available"] = False
    except Exception:
        pass
    return out


def _set_status(**kwargs) -> None:
    with _lock:
        _status.update(kwargs)


def _headers() -> dict:
    return {"X-Cloud-Token": CLOUD_TOKEN} if CLOUD_TOKEN else {}


def enabled() -> bool:
    return bool(CLOUD_URL)


def start() -> None:
    global _started
    if not CLOUD_URL:
        log.warning("未配置 CLOUD_URL，难例样本不会上报（服务器页面将没有待标注卡片）")
        return
    if _started:
        return
    with _lock:
        if _started:
            return
        _started = True
    # 首次启动全量拉取设备优化模板（按 机型+平台）：新装客户端直接拿到调优后的模型与参数
    try:
        tpl_res = sync_device_template()
        if isinstance(tpl_res, dict) and tpl_res.get("reason") == "no_template":
            from . import device_plan

            log.warning("本机型 %s/%s 在服务端还没有已固化的设备优化模板，暂按自动档运行；"
                        "请在服务端「设备优化模板」页优化并固化后重启本服务",
                        device_plan.device_model(), device_plan.platform_name())
    except Exception as exc:
        log.debug("启动时同步设备优化模板失败: %s", exc)
    for i in range(UPLOAD_WORKERS):
        threading.Thread(target=_upload_loop, daemon=True, name=f"cloud-upload-{i}").start()
    if AUTO_RELOAD:
        threading.Thread(target=_poll_loop, daemon=True, name="cloud-model").start()
    # 定期向云端上报本机当前加载的模型指纹（sha256），便于服务端核对设备模型版本
    threading.Thread(target=_model_report_loop, daemon=True, name="cloud-model-report").start()
    log.info("云端同步已启用：%s（设备=%s，上报线程=%d，自动上报=%s，自动更新=%s）",
             CLOUD_URL, DEVICE_ID, UPLOAD_WORKERS, AUTO_UPLOAD, AUTO_RELOAD)


# ---------- 上报 ----------

def _take_quota(kind: str, limit: int) -> bool:
    """占用一次当日难例上报额度，超额返回 False（按本地日期自动重置）。"""
    global _det_day, _det_day_count, _pdet_day, _pdet_day_count
    day = time.strftime("%Y-%m-%d")
    with _lock:
        if kind == "det":
            if _det_day != day:
                _det_day, _det_day_count = day, 0
            if _det_day_count >= limit:
                return False
            _det_day_count += 1
            return True
        if _pdet_day != day:
            _pdet_day, _pdet_day_count = day, 0
        if _pdet_day_count >= limit:
            return False
        _pdet_day_count += 1
        return True


def report_budget() -> dict:
    """当前已用的难例上报额度，便于日志/接口观察。"""
    with _lock:
        return {"det": _det_day_count, "det_max": DET_REPORT_DAILY,
                "pdet": _pdet_day_count, "pdet_max": PDET_REPORT_DAILY}


def _post_sample(image_bytes: bytes, fields: dict) -> dict:
    data = {k: ("" if v is None else str(v)) for k, v in fields.items()}
    files = {"file": ("plate.jpg", image_bytes, "image/jpeg")}
    resp = _session().post(f"{CLOUD_URL}/api/label/samples", data=data, files=files,
                           headers=_headers(), timeout=10)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def submit_report(image_bytes: bytes, pred_text: str = "", pred_conf: float = 0.0,
                  pred_color: str = "", valid: bool = False, source: str = "auto",
                  track_id: int | None = None, extra: dict | None = None,
                  correct_text: str = "", correct_color: str = "",
                  kind: str = "rec", boxes: list | None = None) -> bool:
    """异步上报一条样本（默认车牌识别 rec；kind="det" 时 boxes 为归一化检测框）。"""
    if not CLOUD_URL or not image_bytes:
        return False
    fields = {
        "device_id": DEVICE_ID,
        "country": PLATE_COUNTRY,
        "pred_text": pred_text,
        "pred_conf": f"{float(pred_conf):.4f}",
        "pred_color": pred_color or "",
        "valid": "true" if valid else "false",
        "source": source,
        "track_id": "" if track_id is None else int(track_id),
        "extra": json.dumps(extra or {}, ensure_ascii=False),
        "correct_text": correct_text,
        "correct_color": correct_color,
        "kind": kind,
        "boxes": json.dumps(boxes, ensure_ascii=False) if boxes else "",
    }
    try:
        _queue.put_nowait((image_bytes, fields))
        return True
    except queue.Full:
        with _lock:
            _status["dropped"] += 1
        return False


def report_correct_sync(image_bytes: bytes, pred_text: str = "", pred_conf: float = 0.0,
                        pred_color: str = "", correct_text: str = "",
                        correct_color: str = "", track_id: int | None = None) -> dict:
    """同步上报人工纠错结果，失败抛异常（由接口层转成 HTTP 错误）。"""
    if not CLOUD_URL:
        raise RuntimeError("未配置云端地址（环境变量 CLOUD_URL）")
    fields = {
        "device_id": DEVICE_ID,
        "country": PLATE_COUNTRY,
        "pred_text": pred_text,
        "pred_conf": f"{float(pred_conf):.4f}",
        "pred_color": pred_color or "",
        "valid": "true" if pred_text else "false",
        "source": "correct",
        "track_id": "" if track_id is None else int(track_id),
        "extra": "{}",
        "correct_text": correct_text,
        "correct_color": correct_color,
    }
    sample = _post_sample(image_bytes, fields)
    with _lock:
        _status["uploaded"] += 1
        _status["last_upload_ts"] = time.time()
        _status["last_error"] = ""
    return sample


def _upload_loop() -> None:
    while not _stop.is_set():
        try:
            image_bytes, fields = _queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            _post_sample(image_bytes, fields)
            with _lock:
                _status["uploaded"] += 1
                _status["last_upload_ts"] = time.time()
                _status["last_error"] = ""
        except Exception as exc:
            with _lock:
                _status["failed"] += 1
                _status["last_error"] = str(exc)[:200]
                failed = _status["failed"]
            # 只在首次和每 20 次失败时打一条 WARNING，避免把日志刷满
            if failed == 1 or failed % 20 == 0:
                log.warning("样本上报失败（累计 %d 次）: %s", failed, exc)
            else:
                log.debug("样本上报失败: %s", exc)


SAMPLE_MAX_BYTES = 4 * 1024 * 1024  # 与服务端 /api/label/samples 的单张图片上限一致
_VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck", "bicycle"}


def _box_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _box_contain(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller > 0 else 0.0


def _dedupe_boxes(items: list[dict]) -> list[dict]:
    """合并叠在同一目标上的重复预测框（保留置信度最高的）。

    检测样本上传的是「正式检出 + 弱检出」合并后的框；模型对同一目标常给多个略偏
    的候选框（实测 IoU≈0.35~0.7），直接全部送到标注页会出现同一物体套好几个框。
    与端上 detector._dedupe 同一套阈值：车辆 0.30/0.50，其它类别 0.55/0.75。
    """
    kept: list[dict] = []
    for item in sorted(items, key=lambda d: -float(d.get("conf") or 0.0)):
        bbox = item.get("bbox") or []
        cls = item.get("cls")
        if len(bbox) != 4:
            continue
        dup = False
        for other in kept:
            same_group = cls == other.get("cls")
            both_vehicle = cls in _VEHICLE_CLASSES and other.get("cls") in _VEHICLE_CLASSES
            if not (same_group or both_vehicle):
                continue
            iou_thr, contain_thr = (0.30, 0.50) if both_vehicle else (0.55, 0.75)
            ob = other.get("bbox") or []
            if _box_iou(bbox, ob) >= iou_thr or _box_contain(bbox, ob) >= contain_thr:
                dup = True
                break
        if not dup:
            kept.append(item)
    return kept


def _pdet_best(conf: float, result: dict | None) -> float:
    """车牌定位/识别的综合置信度：优先用入参，缺省回退到识别结果里的置信度。"""
    best = float(conf or 0.0)
    if not best and result:
        best = max(float(result.get("conf") or 0.0), float(result.get("det_conf") or 0.0))
    return best


def rec_needs_report(result: dict | None, prev_plate: str | None = None,
                     good_conf: float = 0.9) -> bool:
    """车牌识别结果是否属于需送审的难例（与 report_result 的准入条件一致，只读判断）。"""
    if not CLOUD_URL or not AUTO_UPLOAD or not result:
        return False
    if not (result.get("raw_image") or result.get("image")):
        return False
    text = result.get("text") or ""
    conf = float(result.get("conf") or 0.0)
    valid = bool(result.get("valid"))
    conflict = bool(valid and prev_plate and prev_plate != text)
    return not (valid and conf >= good_conf and not conflict)


def pdet_needs_report(weak: list[dict] | None, located: bool = False,
                      conf: float = 0.0, result: dict | None = None) -> bool:
    """车牌定位结果是否属于需送审的难例（与 report_plate_detections 的准入条件一致）。"""
    if not CLOUD_URL or not AUTO_UPLOAD:
        return False
    if located and _pdet_best(conf, result) >= PDET_UPLOAD_CONF:
        return False
    return bool(weak) or bool(located)


def plate_sample_due(track, result: dict | None, prev_plate: str | None = None,
                     good_conf: float = 0.9, weak: list[dict] | None = None,
                     located: bool = False, conf: float = 0.0) -> bool:
    """这次车牌结果是否大概率触发样本上报（含节流/去重判断，只读不改状态）。

    中继管线用它决定是否值得为样本等待并硬解高清（如 4K）主码流关键帧，避免为
    会被节流/去重拦掉的结果白抓图；真正的上报仍由 report_result /
    report_plate_detections 内部再判一次。
    """
    if not CLOUD_URL or not AUTO_UPLOAD:
        return False
    now = time.time()
    if pdet_needs_report(weak, located=located, conf=conf, result=result) \
            and now - _pdet_last_ts >= PDET_REPORT_SEC:
        return True
    if rec_needs_report(result, prev_plate=prev_plate, good_conf=good_conf):
        text = result.get("text") or ""
        rconf = float(result.get("conf") or 0.0)
        rvalid = bool(result.get("valid"))
        last = getattr(track, "_cloud_last", None)
        blocked = False
        if last is not None:
            last_text, last_valid, last_conf = last
            if text == last_text and rvalid == last_valid and rconf < last_conf + 0.1:
                blocked = True
        if not blocked:
            dedup_key = (text, rvalid, round(rconf, 1))
            with _recent_lock:
                last_ts = _recent.get(dedup_key, 0.0)
            if not (now - last_ts < 30 and last is None):
                return True
    return False


def report_result(track, result, prev_plate: str | None = None,
                  good_conf: float = 0.9, extra: dict | None = None) -> None:
    """从 PlateWorker 调用：把低质/非法/冲突结果作为难例上报。

    置信度低于 good_conf（默认 0.9）的结果一律上报；同一轨迹同一结果不重复上报；
    同轨迹置信度提升不足 0.1 也不重复；跨轨迹对相同（文本, 置信度档位）做 30 秒去重。
    """
    if not CLOUD_URL or not AUTO_UPLOAD or not result:
        return
    # 优先原分辨率车牌裁剪（最高画质）；预览图经过插值放大，仅作兜底
    image = result.get("raw_image") or result.get("image") or b""
    if not image:
        return
    text = result.get("text") or ""
    conf = float(result.get("conf") or 0.0)
    valid = bool(result.get("valid"))
    conflict = bool(valid and prev_plate and prev_plate != text)
    if valid and conf >= good_conf and not conflict:
        return

    state_key = (text, valid, round(conf, 2))
    last = getattr(track, "_cloud_last", None)
    if last is not None:
        last_text, last_valid, last_conf = last
        if text == last_text and valid == last_valid and conf < last_conf + 0.1:
            return
    track._cloud_last = state_key

    now = time.time()
    dedup_key = (text, valid, round(conf, 1))
    with _recent_lock:
        last_ts = _recent.get(dedup_key, 0.0)
        if now - last_ts < 30 and last is None:
            return
        _recent[dedup_key] = now
        if len(_recent) > 500:
            for k in [k for k, v in _recent.items() if now - v > 300]:
                _recent.pop(k, None)

    extra_info = dict(extra or {})
    extra_info["ocr_attempts"] = getattr(track, "ocr_attempts", 0)
    if conflict:
        extra_info["conflict"] = prev_plate
    submit_report(
        image,
        pred_text=text,
        pred_conf=conf,
        pred_color=result.get("color") or "",
        valid=valid,
        source="auto",
        track_id=getattr(track, "id", None),
        extra=extra_info,
    )


def report_detections(frame, detections: list[dict] | None,
                      weak: list[dict] | None, extra: dict | None = None,
                      frame_fn=None, det_size: tuple[int, int] | None = None,
                      hi_capture_fn=None) -> bool:
    """从检测线程调用：有低可信度检出时上报单帧小图 + 归一化预测框，供云端人工审核标注。

    低可信度包括：介于弱检出下限与正式阈值之间的边界框，以及正式检出里置信度低于
    DET_UPLOAD_CONF（默认 0.9）的框；本帧已正常检出足量目标时说明场景没漏，
    不再上报；再叠加节流、场景签名去重和每日额度。

    frame 可为 None，通过 frame_fn 延迟获取原分辨率大图（仅在上报条件满足时取图，
    避免把模型输入尺寸的缩略图当样本上传）；det_size 为 detections 像素坐标对应的
    检测帧尺寸，缺省用 frame 尺寸。hi_capture_fn 可选：返回 (高清原图, 归一化框列表)
    时优先用高清原图与匹配框上传（如 4K 关键帧抓图后的重新检测结果）。
    """
    global _det_last_ts
    if not CLOUD_URL or not AUTO_UPLOAD or (
            frame is None and frame_fn is None and hi_capture_fn is None):
        return False
    # 太弱的框基本是噪声，人工审核标注价值低，直接丢弃
    useful = [b for b in (weak or []) if float(b.get("conf") or 0.0) >= DET_WEAK_MIN_CONF]
    # 正式检出但置信度不够高的框同样属于需要标注的样本
    unsure = [d for d in (detections or []) if float(d.get("conf") or 0.0) < DET_UPLOAD_CONF]
    missed = not detections and not weak
    if not useful and not unsure and not missed:
        return False
    accepted = len(detections or [])
    # 场景里有目标且都够可信：正常帧不上报
    if accepted and accepted >= DET_REPORT_MIN_ACCEPTED and not unsure:
        return False
    now = time.time()
    if now - _det_last_ts < DET_REPORT_SEC:
        return False

    sig_items = []
    for b in (useful + unsure)[:12]:
        bbox = b.get("bbox") or [0, 0, 0, 0]
        sig_items.append((str(b.get("cls") or ""), round(float(bbox[0]) * 10),
                          round(float(bbox[1]) * 10)))
    sig = tuple(sorted(sig_items))
    if not sig:
        # 整帧什么都没检出的漏检样本没有框，单独归类，60 秒内只传一次
        sig = (("_missed",),)
    with _recent_lock:
        if now - _det_recent.get(sig, 0.0) < 60:
            return False
        _det_recent[sig] = now
        if len(_det_recent) > 300:
            for k in [k for k, v in _det_recent.items() if now - v > 600]:
                _det_recent.pop(k, None)

    # 额度先扣：没额度时不必再花时间抓高清大图
    if not _take_quota("det", DET_REPORT_DAILY):
        return False

    hi_used = False
    boxes: list[dict] = []
    if hi_capture_fn is not None:
        try:
            hi = hi_capture_fn()
        except Exception as exc:
            log.debug("高清样本抓取失败: %s", exc)
            hi = None
        if hi:
            frame, boxes = hi
            hi_used = True
    if not hi_used:
        if frame is None:
            try:
                frame = frame_fn() if frame_fn is not None else None
            except Exception as exc:
                log.debug("获取检测样本原图失败: %s", exc)
                frame = None
            if frame is None:
                return False
        if det_size:
            dw, dh = int(det_size[0]), int(det_size[1])
        else:
            dw, dh = int(frame.shape[1]), int(frame.shape[0])
        if dw <= 0 or dh <= 0:
            dw, dh = int(frame.shape[1]), int(frame.shape[0])
        for det in unsure:
            bbox = det.get("bbox") or [0, 0, 0, 0]
            if len(bbox) != 4:
                continue
            x, y, bw, bh = (float(v) for v in bbox)
            boxes.append({
                "cls": det.get("cls") or "",
                "bbox": [round(max(0.0, min(x / dw, 1.0)), 5),
                         round(max(0.0, min(y / dh, 1.0)), 5),
                         round(max(0.0, min(bw / dw, 1.0)), 5),
                         round(max(0.0, min(bh / dh, 1.0)), 5)],
                "conf": round(float(det.get("conf") or 0.0), 4),
            })
        for b in useful:
            bbox = b.get("bbox") or [0, 0, 0, 0]
            if len(bbox) != 4:
                continue
            boxes.append({"cls": b.get("cls") or "", "bbox": [round(float(v), 5) for v in bbox],
                          "conf": round(float(b.get("conf") or 0.0), 4)})
    if frame is None:
        return False
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return False
    boxes = [b for b in boxes
             if b.get("cls") and len(b.get("bbox") or []) == 4
             and b["bbox"][2] > 0.001 and b["bbox"][3] > 0.001]
    # 同一物体只保留一个预标注框（正式+弱检出合并后去重），避免标注页叠好几个框
    boxes = _dedupe_boxes(boxes)
    boxes = boxes[:DET_REPORT_MAX_BOXES]

    import cv2

    # 始终上传原分辨率画面（4K 源就上传 4K）：只用 JPEG 质量阶梯适配服务端
    # 4MB 上限，不再缩小分辨率
    img = frame
    quality = 90
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    image_bytes = buf.tobytes()
    limit = SAMPLE_MAX_BYTES
    while len(image_bytes) > limit and quality > 30:
        quality -= 15
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return False
        image_bytes = buf.tobytes()
    if len(image_bytes) > limit:
        log.debug("检测样本图片超过服务端大小限制（%d 字节），跳过上传", len(image_bytes))
        return False

    info = dict(extra or {})
    info["weak"] = len(useful)
    info["unsure"] = len(unsure)
    info["accepted"] = len(detections or [])
    info["missed"] = bool(missed)
    info["hi"] = bool(hi_used)
    ok = submit_report(image_bytes, kind="det", boxes=boxes, source="auto", extra=info)
    if ok:
        _det_last_ts = now
    return ok


def report_plate_detections(crop, weak: list[dict] | None,
                            extra: dict | None = None,
                            located: bool = False, decoded: bool = False,
                            conf: float = 0.0, result: dict | None = None) -> bool:
    """从车牌 OCR 线程调用：车牌定位不可信时上报车辆小图 + 归一化框/4 角点，
    供云端人工审核标注（kind="pdet"）。

    上报条件：没定位到车牌；或已定位但检测/识别置信度低于 PDET_UPLOAD_CONF（默认 0.9）。
    已定位且置信度够高的正常车辆不传，避免每辆车都传一次。
    weak 中的 bbox/quad 已是相对 crop 的归一化坐标；节流 + 场景签名去重 + 每日额度。
    """
    global _pdet_last_ts
    if not CLOUD_URL or not AUTO_UPLOAD or crop is None:
        return False
    best = _pdet_best(conf, result)
    if located and best >= PDET_UPLOAD_CONF:
        return False
    # 既没候选框也没定位结果的样本无从标注，跳过
    if not weak and not located:
        return False
    now = time.time()
    if now - _pdet_last_ts < PDET_REPORT_SEC:
        return False

    h, w = crop.shape[:2]
    if w <= 0 or h <= 0:
        return False

    boxes: list[dict] = []
    sig_items = []
    # weak 里的框已是相对 crop 的归一化坐标，直接使用
    for b in list(weak or [])[:PDET_REPORT_MAX_BOXES]:
        nb = b.get("bbox") or []
        nq = b.get("quad") or []
        if len(nb) != 4 or len(nq) != 4:
            continue
        try:
            nb = [round(max(0.0, min(float(v), 1.0)), 5) for v in nb]
            nq = [[round(max(0.0, min(float(p[0]), 1.0)), 5),
                   round(max(0.0, min(float(p[1]), 1.0)), 5)] for p in nq]
        except (TypeError, ValueError, IndexError):
            continue
        if nb[2] <= 0.001 or nb[3] <= 0.001:
            continue
        cls = b.get("cls") or "single"
        boxes.append({"cls": cls, "bbox": nb, "quad": nq})
        sig_items.append((str(cls), round(nb[0] * 20), round(nb[1] * 20),
                          round(nb[2] * 20), round(nb[3] * 20)))
    # 未定位样本没有预测框是正常的，boxes 为空照常上传，供人工框选
    sig = tuple(sorted(sig_items))
    if not sig:
        # 无候选框按「未定位」归类，同一辆车 60 秒内只传一次
        sig = (("_no_box",),)
    with _recent_lock:
        if now - _pdet_recent.get(sig, 0.0) < 60:
            return False
        _pdet_recent[sig] = now
        if len(_pdet_recent) > 300:
            for k in [k for k, v in _pdet_recent.items() if now - v > 600]:
                _pdet_recent.pop(k, None)

    if not _take_quota("pdet", PDET_REPORT_DAILY):
        return False

    import cv2

    # 车辆裁图来自源最高画质帧（4K 源即 4K 原生像素），不再降采样到 1280；
    # 只用 JPEG 质量阶梯适配服务端 4MB 上限
    img = crop
    quality = 90
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    image_bytes = buf.tobytes()
    limit = SAMPLE_MAX_BYTES
    while len(image_bytes) > limit and quality > 30:
        quality -= 15
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return False
        image_bytes = buf.tobytes()
    if len(image_bytes) > limit:
        log.debug("车牌检测样本图片超过服务端大小限制（%d 字节），跳过上传", len(image_bytes))
        return False

    info = dict(extra or {})
    info["weak"] = len(boxes)
    info["conf"] = round(best, 3)
    info["located"] = bool(located)
    ok = submit_report(image_bytes, kind="pdet", boxes=boxes, source="auto", extra=info)
    if ok:
        _pdet_last_ts = now
    return ok


# ---------- 模型拉取 / 热更新 ----------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# kind → (version_key, sha_key, reload_key, error_key, update_key, date_key)
_MODEL_KEYS = {
    "rec": ("model_version", "model_sha", "last_reload_ts", "last_error", "model_update_available", "model_date"),
    "det": ("det_model_version", "det_model_sha", "det_last_reload_ts", "det_last_error", "det_update_available", "det_model_date"),
    "pdet": ("plate_model_version", "plate_model_sha", "plate_last_reload_ts", "plate_last_error", "plate_update_available", "plate_model_date"),
}


def _model_date(model: dict) -> str:
    """服务端模型登记时间（created_at）转本地日期 YYYY-MM-DD。"""
    try:
        ts = float(model.get("created_at") or 0)
    except (TypeError, ValueError):
        return ""
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts > 0 else ""


_skip_logged: set[tuple] = set()


def _model_targets() -> dict[str, dict]:
    """自动判断当前设备每个模型应拉取的后端/平台/格式与本地落盘路径。

    - RK3568/RK3588/RK3576 等带 rknnlite 的板子 → rknn（本地落盘 models/rknn/*_rk3576.rknn）
    - 有 PyTorch+CUDA 的桌面 GPU → torch（原 .pt/.pth 路径）
    - 无可用 GPU 但有 onnxruntime 的机器 → onnx（models/rknn/*.onnx）
    RK3568 刚装好、models/rknn 还没有模型文件时也会判断为 rknn，先从云端拉对应产物。
    """
    from . import edge_infer
    from . import plate as pm
    from .detector import (
        DET_WEIGHTS,
        META_PATH as DET_META,
        ONNX_WEIGHTS as DET_ONNX,
        RKNN_WEIGHTS as DET_RKNN,
    )

    platform = edge_infer.platform_name()
    specs = {
        "det": ("CCTV_DET_BACKEND", DET_WEIGHTS, DET_RKNN, DET_ONNX, DET_META),
        "pdet": ("CCTV_PLATE_BACKEND", pm.POSE_WEIGHTS, pm.POSE_RKNN, pm.POSE_ONNX, pm.POSE_META),
        "rec": ("CCTV_PLATE_BACKEND", pm.REC_WEIGHTS, pm.REC_RKNN, pm.REC_ONNX, pm.REC_META),
    }
    out: dict[str, dict] = {}
    for kind, (force_env, torch_path, rknn_path, onnx_path, meta_path) in specs.items():
        backend = edge_infer.runtime_backend(force_env)
        if backend == "rknn":
            path, meta, fmt = rknn_path, meta_path, "rknn"
        elif backend == "onnx":
            path, meta, fmt = onnx_path, meta_path, "onnx"
        else:
            path, meta, fmt = torch_path, None, ("pth" if kind == "rec" else "pt")
        out[kind] = {
            "backend": backend,
            "platform": platform,
            "format": fmt,
            "accelerator": edge_infer.accelerator_name(backend),
            "path": path,
            "meta": meta,
        }
    return out


def _artifact_format(model: dict) -> tuple[str, str]:
    """从云端模型记录推断 (format, platform)，兼容字段/路径/后缀多种写法。"""
    metrics = model.get("metrics") if isinstance(model.get("metrics"), dict) else {}
    fmt = str(
        model.get("format") or model.get("artifact_format") or model.get("file_format")
        or metrics.get("format") or metrics.get("artifact_format") or ""
    ).strip().lower().lstrip(".")
    plat = str(
        model.get("platform") or model.get("soc") or model.get("target_platform")
        or metrics.get("platform") or metrics.get("soc") or ""
    ).strip().lower()
    if not fmt:
        for raw in (model.get("path"), model.get("name"), model.get("version"), model.get("download_url")):
            if not raw:
                continue
            suffix = Path(str(raw).split("?")[0]).suffix.lower().lstrip(".")
            if suffix in ("rknn", "onnx", "pt", "pth", "engine", "torchscript"):
                fmt = suffix
                break
    return fmt, plat


_PLATFORM_ALIASES = {
    "amd64": "x86_64", "x64": "x86_64",
    "aarch64": "arm64", "armv8": "arm64", "armv8l": "arm64",
}
_GENERIC_PLATFORMS = {"", "any", "generic", "all", "unknown"}


def _norm_platform(value) -> str:
    p = str(value or "").strip().lower()
    return _PLATFORM_ALIASES.get(p, p)


def _platform_ok(plat: str, want: str) -> bool:
    p, w = _norm_platform(plat), _norm_platform(want)
    if p in _GENERIC_PLATFORMS or w in _GENERIC_PLATFORMS:
        return True
    if p == w:
        return True
    # 同代同 NPU 的芯片产物可互用
    if {p, w} <= {"rk3566", "rk3568"}:
        return True
    if {p, w} <= {"rk3588", "rk3588s"}:
        return True
    return False


def _artifact_compatible(model: dict, target: dict, kind: str = "") -> tuple[bool, str]:
    """判断云端返回的模型产物是否适配本机（后端格式 + 平台/架构）。"""
    fmt, plat = _artifact_format(model)
    backend = str(target.get("backend") or "torch")
    want_plat = str(target.get("platform") or "").strip().lower()
    if backend == "torch":
        if fmt not in ("pt", "pth", "torch"):
            return False, f"格式 {fmt or '未知'}（本机使用 PyTorch 权重 .pt/.pth）"
    elif fmt != backend:
        return False, f"格式 {fmt or '未知'}（本机需要 .{backend}）"
    if not _platform_ok(plat, want_plat):
        return False, f"平台 {plat or '未知'}（本机需要 {want_plat}）"
    return True, ""


def _note_skip(kind: str, model: dict, reason: str, target: dict) -> None:
    key = (kind, model.get("version"), model.get("sha256"), target.get("backend"),
           target.get("platform"), reason)
    with _lock:
        first = key not in _skip_logged
        if first:
            _skip_logged.add(key)
            if len(_skip_logged) > 64:
                _skip_logged.clear()
                _skip_logged.add(key)
    if first:
        log.info("云端 %s 模型 %s 与本机不匹配（%s），跳过同步；等待服务端提供 %s/%s 产物",
                 kind, model.get("version") or model.get("path") or "?",
                 reason, target.get("platform"), target.get("format") or target.get("backend"))


def _model_url(model: dict, version: str) -> str:
    url = str(model.get("download_url") or model.get("url") or "").strip()
    if not url:
        url = f"/api/label/models/{version}/download"
    if url.startswith(("http://", "https://")):
        return url
    return CLOUD_URL + ("" if url.startswith("/") else "/") + url


def _check_artifact_bytes(data: bytes, target: dict, version: str) -> None:
    if str(target.get("backend") or "") == "rknn" and not data.startswith(b"RKNN"):
        raise RuntimeError(f"下载文件不是有效的 RKNN 模型（{version}）")


def _fetch_meta(model: dict, target: dict) -> bytes | None:
    """边缘产物若附带 meta（类别名/imgsz）则一并下载；没有则沿用本地 meta。"""
    meta = model.get("meta")
    if isinstance(meta, dict):
        return json.dumps(meta, ensure_ascii=False).encode("utf-8")
    meta_url = str(model.get("meta_url") or "").strip()
    if not meta_url:
        return None
    url = meta_url if meta_url.startswith(("http://", "https://")) else (
        CLOUD_URL + ("" if meta_url.startswith("/") else "/") + meta_url
    )
    try:
        resp = _session().get(url, headers=_headers(), timeout=30)
        resp.raise_for_status()
        data = resp.content
        if data and isinstance(json.loads(data.decode("utf-8")), dict):
            return data
    except Exception as exc:
        log.warning("下载模型 meta 失败（沿用本地 meta）: %s", exc)
    return None


def _model_specs():
    targets = _model_targets()
    base = [
        # 先同步 det/pdet 再同步 rec，避免首次启动时车牌模块初始化缺少检测模型
        ("det", _reload_detector, _MODEL_KEYS["det"]),
        ("pdet", plate_mod.reload_detector, _MODEL_KEYS["pdet"]),
        ("rec", plate_mod.reload_recognizer, _MODEL_KEYS["rec"]),
    ]
    out = []
    for kind, reload_fn, keys in base:
        info = targets[kind]
        out.append((kind, Path(info["path"]), reload_fn, keys, info))
    return out


def rknn_quant() -> str:
    """RKNN 模型请求的量化精度（CCTV_RKNN_QUANT，未设置时 fp16）。

    服务端的 INT8 混合量化已修复（把输出拼接层 "-rs" 固定为 float16，避免 bbox 数值
    范围把置信度量化成 0），RK3568 NPU 上 INT8 吞吐约为 FP16 的 2 倍；start.sh 默认
    导出 CCTV_RKNN_QUANT=int8，服务端没有该量化产物时会自动回退下发 fp16。
    """
    return (os.environ.get("CCTV_RKNN_QUANT") or "fp16").strip().lower() or "fp16"


def _fetch_latest(kind: str, target: dict | None = None) -> dict | None:
    # 带上设备标识与国家：服务端除按平台/格式匹配产物外，还可按设备/国家路由模型、记录缺失请求
    params = {"kind": kind, "device_id": DEVICE_ID, "country": PLATE_COUNTRY}
    if target:
        params["platform"] = target.get("platform") or ""
        params["format"] = target.get("format") or ""
        params["backend"] = target.get("backend") or ""
        if target.get("accelerator"):
            params["accelerator"] = target["accelerator"]
        if target.get("backend") == "rknn":
            params["quant"] = rknn_quant()
    resp = _session().get(f"{CLOUD_URL}/api/label/models/latest", params=params,
                          headers=_headers(), timeout=10)
    resp.raise_for_status()
    model = (resp.json() or {}).get("model") or None
    # 服务端按量化精确筛选时，其它平台的同量化产物（如 rk3568 int8）会盖住当前平台的
    # fp16 产物导致返回 null；此时降级按 fp16 再查一次，拿到当前平台可用的构建。
    if model is None and params.get("quant") and params["quant"] != "fp16":
        p2 = dict(params)
        p2["quant"] = "fp16"
        resp2 = _session().get(f"{CLOUD_URL}/api/label/models/latest", params=p2,
                               headers=_headers(), timeout=10)
        if resp2.ok:
            model = (resp2.json() or {}).get("model") or None
    return model


def _download_det_onnx(dest: Path | str | None = None) -> dict | None:
    """下载检测模型的 ONNX 产物，成功返回服务端 model 结构（失败返回 None）。"""
    if not CLOUD_URL:
        return None
    try:
        from . import edge_infer
        from .detector import META_PATH as DET_META, ONNX_WEIGHTS

        dest_path = Path(dest) if dest else ONNX_WEIGHTS
        target = {
            "backend": "onnx",
            "format": "onnx",
            "platform": edge_infer.platform_name(),
            "accelerator": edge_infer.accelerator_name("onnx"),
            "meta": DET_META,
        }
        model = _fetch_latest("det", target)
        if not model:
            return None
        version = model.get("version") or ""
        sha = model.get("sha256") or ""
        if dest_path.exists() and sha and _sha256(dest_path) == sha:
            return model
        resp = _session().get(_model_url(model, version), headers=_headers(), timeout=180)
        resp.raise_for_status()
        data = resp.content
        if not data:
            return None
        if sha and hashlib.sha256(data).hexdigest() != sha:
            log.warning("下载的 ONNX 检测模型 sha256 校验失败（%s）", version)
            return None
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_name(dest_path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest_path)
        meta_bytes = _fetch_meta(model, target)
        if meta_bytes and DET_META is not None:
            try:
                DET_META.parent.mkdir(parents=True, exist_ok=True)
                DET_META.write_bytes(meta_bytes)
            except OSError:
                pass
        log.info("已下载检测 ONNX 回退模型：%s（sha %s）", version, sha[:12])
        return model
    except Exception as exc:
        log.warning("下载检测 ONNX 回退模型失败: %s", exc)
        return None


def fetch_det_onnx(dest: Path | str | None = None) -> bool:
    """下载检测模型的 ONNX 产物（RKNN 模型不可用/量化异常时作回退模型）。"""
    return _download_det_onnx(dest) is not None


def _download_pdet_onnx() -> dict | None:
    """下载车牌检测 ONNX 产物（云端尚未提供当前平台 RKNN 时兜底）。"""
    if not CLOUD_URL:
        return None
    try:
        from . import edge_infer, plate as pm

        target = {
            "backend": "onnx",
            "format": "onnx",
            "platform": edge_infer.platform_name(),
            "accelerator": edge_infer.accelerator_name("onnx"),
            "meta": pm.POSE_META,
        }
        model = _fetch_latest("pdet", target)
        if not model:
            return None
        version = model.get("version") or ""
        sha = model.get("sha256") or ""
        dest = Path(pm.POSE_ONNX)
        if dest.exists() and sha and _sha256(dest) == sha:
            return model
        resp = _session().get(_model_url(model, version), headers=_headers(), timeout=180)
        resp.raise_for_status()
        data = resp.content
        if not data:
            return None
        if sha and hashlib.sha256(data).hexdigest() != sha:
            log.warning("下载的车牌检测 ONNX 模型 sha256 校验失败（%s）", version)
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        meta_bytes = _fetch_meta(model, target)
        if meta_bytes:
            try:
                pm.POSE_META.parent.mkdir(parents=True, exist_ok=True)
                pm.POSE_META.write_bytes(meta_bytes)
            except OSError:
                pass
        log.info("已下载车牌检测 ONNX 回退模型：%s（sha %s）", version, sha[:12])
        return model
    except Exception as exc:
        log.warning("下载车牌检测 ONNX 回退模型失败: %s", exc)
        return None


def _pick_rknn_det_fallback(target: dict):
    """云端 latest 没路由到当前平台 RKNN 检测产物时，从平台可用版本里挑一个。

    例如 RK3576 上只有 det-yolo11n-160/320/640 等平台产物的下载接口可用、但
    /models/latest 仍路由到通用 yolo26s（尚未转换出 rk3576 产物）。按设备档位
    的目标输入宽度优先选择接近的版本，避免新平台一直退回慢速 ONNX。
    """
    try:
        from . import det_input, hardware
        variants = det_input._probe_variants(target)
        if not variants:
            return None
        try:
            prof = hardware.route()
            want_w = int((prof.get("input") or [640, 384])[0] or 640)
        except Exception:
            want_w = 640
        le = [v for v in variants if v[2] <= want_w]
        if le:
            return sorted(le, key=lambda v: (abs(v[2] - want_w), v[2]))[0]
        return min(variants, key=lambda v: v[2])
    except Exception:
        return None


def _peek_model(kind: str, local: Path, update_key: str, date_key: str,
                target: dict | None = None) -> bool:
    """只查询云端最新模型是否比本地新，不下载。"""
    if kind == "det":
        try:
            from . import det_input
            if det_input.cloud_pin():
                _set_status(**{update_key: False})
                return False
        except Exception:
            pass
    try:
        model = _fetch_latest(kind, target)
        if not model:
            _set_status(**{update_key: False})
            return False
        if target:
            ok, reason = _artifact_compatible(model, target, kind)
            if not ok:
                _note_skip(kind, model, reason, target)
                _set_status(**{update_key: False})
                return False
        sha = model.get("sha256") or ""
        local_sha = _cached_sha256(Path(local)) if Path(local).exists() else ""
        newer = bool(sha and local_sha != sha)
        updates = {update_key: newer}
        if not newer:
            updates[date_key] = _model_date(model)
        _set_status(**updates)
        return newer
    except Exception as exc:
        log.debug("检查模型更新失败(%s): %s", kind, exc)
        return bool(status().get(update_key))


def _missing_models() -> bool:
    """本地是否还存在尚未落盘的模型文件（首次部署 / 云端刚发布产物时用于加快重试）。"""
    for _k, local, _reload, _keys, _target in _model_specs():
        if not Path(local).exists():
            return True
    return False


def check_updates_now(kind: str | None = None) -> dict:
    """检查服务端是否有新版本（只比对 sha，不下载），刷新页面上的升级图标。

    本地缺模型文件（首次部署 / 云端刚发布对应产物）时不等下一个全量更新周期，
    发现云端有匹配产物就立即下载并热加载。
    """
    if not CLOUD_URL:
        return status()
    missing = False
    for k, local, _reload, keys, target in _model_specs():
        if kind and k != kind:
            continue
        newer = _peek_model(k, local, keys[4], keys[5], target)
        if newer and not Path(local).exists():
            missing = True
    _set_status(last_peek_ts=time.time())
    if missing:
        return update_model_now(kind)
    return status()


def _sync_model(kind: str, local: Path, reload_fn, keys: tuple[str, str, str, str, str, str],
                target: dict | None = None) -> None:
    """检查并热更新单个模型。
    keys=(version_key, sha_key, reload_key, error_key, update_key, date_key)。"""
    ver_key, sha_key, reload_key, err_key, upd_key, date_key = keys
    target = target or {}
    backend = str(target.get("backend") or "torch")
    is_edge = backend in ("rknn", "onnx")
    if kind == "det":
        try:
            from . import det_input
            pin = det_input.cloud_pin()
        except Exception:
            pin = None
        if pin:
            # 页面固定了检测模型输入版本：不被云端 active 最新版覆盖，文件缺失时才补拉
            if not Path(local).exists():
                try:
                    det_input.ensure_pinned(Path(local))
                except Exception as exc:
                    _set_status(**{err_key: f"固定模型输入重新下载失败: {exc}"[:200]})
            _set_status(**{ver_key: pin.get("version") or "", sha_key: pin.get("sha256") or "",
                           upd_key: False, err_key: ""})
            return
    try:
        model = _fetch_latest(kind, target or None)
        if not model:
            if kind == "det" and backend == "rknn":
                # latest 没路由到当前平台 RKNN 检测产物时，先尝试平台下其它可用版本
                # （如新平台先从已转换的较小输入版本恢复 NPU 推理）
                picked = _pick_rknn_det_fallback(target)
                if picked:
                    sv, fam, w, _h = picked
                    try:
                        from . import det_input
                        data, filename = det_input._download_variant(sv, target)
                        dest = Path(local)
                        meta_path = Path(str(target.get("meta") or "")) if target.get("meta") else Path("")
                        old_dest = dest.read_bytes() if dest.is_file() else None
                        old_meta = meta_path.read_bytes() if meta_path and meta_path.is_file() else None
                        ok = False
                        try:
                            det_input._write_model_files(dest, meta_path, data, w, input_hw=(w, _h))
                            ok = bool(reload_fn(dest))
                            if not ok:
                                raise RuntimeError("模型加载/预热未通过")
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
                            except Exception:
                                pass
                            raise
                        ver = det_input._version_from_filename(sv, filename, target)
                        sha = hashlib.sha256(data).hexdigest()
                        _set_status(**{ver_key: ver, sha_key: sha,
                                       date_key: time.strftime("%Y-%m-%d"),
                                       upd_key: False, err_key: ""})
                        fb_key = (kind, "rknn-variant", sv, w)
                        with _lock:
                            first = fb_key not in _skip_logged
                            if first:
                                _skip_logged.add(fb_key)
                        if first:
                            log.warning("云端 latest 暂未路由 %s 检测产物，已自动选用平台可用版本"
                                        " %s（imgsz=%d，%s）",
                                        target.get("platform") or "当前", sv, w, ver)
                        return
                    except Exception as exc:
                        log.warning("平台 RKNN 检测兜底版本切换失败（%s）: %s", sv, exc)
                # 没有任何平台 RKNN 产物可用：用通用 ONNX 检测产物兜底，
                # 避免新设备一直卡在「检测模型尚未就绪」；
                # 后续 RKNN 产物生成后，上面的正常分支会自动下载并切回 NPU。
                fb = _download_det_onnx()
                if fb is not None:
                    try:
                        from .detector import ONNX_WEIGHTS
                        reloaded = bool(reload_fn(Path(ONNX_WEIGHTS)))
                    except Exception as exc:
                        reloaded = False
                        log.warning("检测 ONNX 兜底模型加载失败: %s", exc)
                    if reloaded:
                        ver = str(fb.get("version") or "")
                        sha = str(fb.get("sha256") or "")
                        _set_status(**{ver_key: ver, sha_key: sha,
                                       date_key: _model_date(fb), upd_key: False,
                                       err_key: ""})
                        fb_key = (kind, "onnx-fallback", ver)
                        with _lock:
                            first = fb_key not in _skip_logged
                            if first:
                                _skip_logged.add(fb_key)
                        if first:
                            log.warning("云端尚无 %s 平台的 RKNN 检测产物，已用 ONNX 模型兜底"
                                        "（%s，CPU 推理）；待服务端生成 RKNN 产物后会自动切回 NPU",
                                        target.get("platform") or "当前", ver)
                        return
            if kind == "pdet" and backend == "rknn":
                # 车牌检测同样可能先没有当前平台 RKNN 产物：用通用 ONNX 兜底
                fb = _download_pdet_onnx()
                if fb is not None:
                    try:
                        from . import plate as pm
                        reloaded = bool(reload_fn(Path(pm.POSE_ONNX)))
                    except Exception as exc:
                        reloaded = False
                        log.warning("车牌检测 ONNX 兜底模型加载失败: %s", exc)
                    if reloaded:
                        ver = str(fb.get("version") or "")
                        sha = str(fb.get("sha256") or "")
                        _set_status(**{ver_key: ver, sha_key: sha,
                                       date_key: _model_date(fb), upd_key: False,
                                       err_key: ""})
                        fb_key = (kind, "onnx-fallback", ver)
                        with _lock:
                            first = fb_key not in _skip_logged
                            if first:
                                _skip_logged.add(fb_key)
                        if first:
                            log.warning("云端尚无 %s 平台的车牌检测 RKNN 产物，已用 ONNX 模型兜底"
                                        "（%s，CPU 推理）；待 RKNN 产物生成后会自动切回 NPU",
                                        target.get("platform") or "当前", ver)
                        return
            _set_status(**{err_key: "", upd_key: False})
            return
        if target:
            ok, reason = _artifact_compatible(model, target, kind)
            if not ok:
                _note_skip(kind, model, reason, target)
                _set_status(**{err_key: "", upd_key: False})
                return
        version = model.get("version") or ""
        sha = model.get("sha256") or ""
        date_str = _model_date(model)
        local_sha = _sha256(local) if local.exists() else ""
        if sha and local_sha == sha:
            _set_status(**{ver_key: version, sha_key: sha, err_key: "",
                           upd_key: False, date_key: date_str})
            return
        # 服务端版本比本地新：先点亮升级标记，下载并热加载成功后再熄灭
        _set_status(**{upd_key: True})

        dl = _session().get(_model_url(model, version), headers=_headers(), timeout=120)
        dl.raise_for_status()
        data = dl.content
        if not data:
            raise RuntimeError("下载的模型文件为空")
        actual = hashlib.sha256(data).hexdigest()
        if sha and actual != sha:
            raise RuntimeError("模型校验失败（sha256 不一致）")
        if is_edge:
            _check_artifact_bytes(data, target, version)
        meta_bytes = _fetch_meta(model, target) if is_edge else None
        meta_path = Path(target["meta"]) if is_edge and target.get("meta") else None
        meta_old = None
        if is_edge and meta_bytes and meta_path is not None and meta_path.exists():
            try:
                meta_old = meta_path.read_bytes()
            except OSError:
                meta_old = None

        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".tmp")
        tmp.write_bytes(data)
        prev = local.with_name(local.name + ".prev") if is_edge else None
        if is_edge and local.exists():
            try:
                shutil.copy2(local, prev)
            except OSError:
                prev = None
        elif local.exists():
            bak = local.with_name(local.name + ".bak")
            try:
                if not bak.exists():
                    shutil.copy2(local, bak)
            except OSError:
                pass
        os.replace(tmp, local)
        if meta_bytes and meta_path is not None:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
            meta_tmp.write_bytes(meta_bytes)
            os.replace(meta_tmp, meta_path)
        try:
            reloaded = bool(reload_fn(local))
        except Exception as exc:
            reloaded = False
            log.warning("模型热加载异常(%s): %s", kind, exc)
        if reloaded:
            now = time.time()
            _set_status(**{ver_key: version, sha_key: actual, reload_key: now,
                           err_key: "", upd_key: False, date_key: date_str})
            if prev is not None:
                try:
                    prev.unlink(missing_ok=True)
                except OSError:
                    pass
            mode = f"{target.get('backend')}/{target.get('platform')}" if target else "torch"
            log.info("云端模型已更新并热加载：%s（%s，%s）", version, kind, mode)
        else:
            if is_edge:
                # 边缘后端热更新失败：回滚模型/meta 文件，保留旧模型继续运行
                try:
                    if prev is not None and prev.exists():
                        shutil.copy2(prev, local)
                    else:
                        local.unlink(missing_ok=True)
                except OSError:
                    pass
                if meta_bytes and meta_path is not None:
                    try:
                        if meta_old is not None:
                            meta_path.write_bytes(meta_old)
                        else:
                            meta_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            # 把热加载失败的具体原因（如 RKNN 加载/预热异常、模型文件缺失）带出来，便于定位
            detail = ""
            try:
                if kind in ("pdet", "rec"):
                    detail = plate_mod.last_edge_error()
                else:
                    from . import pipeline
                    detail = getattr(pipeline.get_detector(), "last_error", "") or ""
            except Exception:
                detail = ""
            msg = "模型热加载失败（保留旧模型运行，重启后生效）"
            raise RuntimeError(f"{msg}：{detail}" if detail else msg)
    except Exception as exc:
        log.debug("检查云端模型失败(%s): %s", kind, exc)
        _set_status(**{err_key: str(exc)[:200]})


def _reload_detector(path: Path) -> bool:
    from . import pipeline
    return pipeline.get_detector().reload_model(path)


def _template_model_urls(entry: dict) -> tuple[str, str]:
    aid = int(entry.get("artifact_id") or 0)
    if aid <= 0:
        return "", ""
    base = f"{CLOUD_URL}/api/label/models/artifact/{aid}"
    return base + "/download", base + "/meta"


def _apply_template_models(tmpl: dict) -> dict:
    """按设备优化模板下载模型产物到本地并热加载（失败回滚旧文件）。"""
    from . import device_plan

    results: dict = {}
    specs = {k: (local, reload_fn, keys, target)
             for k, local, reload_fn, keys, target in _model_specs()}
    cfg = tmpl.get("config") if isinstance(tmpl.get("config"), dict) else {}
    models = cfg.get("models") if isinstance(cfg.get("models"), dict) else {}
    for kind, entry in models.items():
        if not isinstance(entry, dict) or kind not in specs:
            continue
        aid = int(entry.get("artifact_id") or 0)
        if aid <= 0:
            results[kind] = {"ok": False, "skipped": True, "error": "模板未包含该模型产物"}
            continue
        ctry = str(entry.get("country") or "").strip().upper()
        if ctry and ctry != PLATE_COUNTRY and kind in ("pdet", "rec"):
            results[kind] = {"ok": False, "skipped": True,
                             "error": f"模板国家 {ctry} 与本机 {PLATE_COUNTRY} 不一致"}
            continue
        local, reload_fn, keys, target = specs[kind]
        ver_key, sha_key, reload_key, err_key, upd_key, date_key = keys
        expected = str(entry.get("sha256") or "")
        local_path = Path(local)
        try:
            if expected and local_path.is_file() and _cached_sha256(local_path) == expected:
                _set_status(**{ver_key: entry.get("display_version") or entry.get("version") or "",
                               sha_key: expected, err_key: "", upd_key: False})
                results[kind] = {"ok": True, "changed": False}
                continue
            dl_url, meta_url = _template_model_urls(entry)
            resp = _session().get(dl_url, headers=_headers(), timeout=180)
            resp.raise_for_status()
            data = resp.content
            if not data:
                raise RuntimeError("模板模型下载为空")
            actual = hashlib.sha256(data).hexdigest()
            if expected and actual != expected:
                raise RuntimeError("模板模型校验失败（sha256 不一致）")
            if str(entry.get("format") or "") == "rknn" and not data.startswith(b"RKNN"):
                raise RuntimeError("模板模型不是有效 RKNN 文件")
            meta_bytes = None
            if meta_url:
                try:
                    mr = _session().get(meta_url, headers=_headers(), timeout=30)
                    if mr.ok and mr.content:
                        if isinstance(json.loads(mr.content.decode("utf-8")), dict):
                            meta_bytes = mr.content
                except Exception:
                    meta_bytes = None
            local_path.parent.mkdir(parents=True, exist_ok=True)
            prev = local_path.with_name(local_path.name + ".prev")
            if local_path.exists():
                try:
                    shutil.copy2(local_path, prev)
                except OSError:
                    prev = None
            tmp = local_path.with_name(local_path.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, local_path)
            meta_path = Path(str(target.get("meta") or "")) if target.get("meta") else None
            meta_old = None
            if meta_bytes and meta_path is not None:
                if meta_path.exists():
                    try:
                        meta_old = meta_path.read_bytes()
                    except OSError:
                        meta_old = None
                meta_path.parent.mkdir(parents=True, exist_ok=True)
                mt = meta_path.with_name(meta_path.name + ".tmp")
                mt.write_bytes(meta_bytes)
                os.replace(mt, meta_path)
            try:
                reloaded = bool(reload_fn(local_path))
            except Exception as exc:
                reloaded = False
                log.warning("模板模型热加载异常(%s): %s", kind, exc)
            if not reloaded:
                raise RuntimeError("模板模型加载/预热失败")
            if prev is not None:
                try:
                    prev.unlink(missing_ok=True)
                except OSError:
                    pass
            version = str(entry.get("display_version") or entry.get("version") or "")
            _set_status(**{ver_key: version, sha_key: actual, reload_key: time.time(),
                           err_key: "", upd_key: False, date_key: time.strftime("%Y-%m-%d")})
            log.info("设备模板模型已应用：%s（%s，sha %s）", version, kind, actual[:12])
            results[kind] = {"ok": True, "changed": True, "version": version, "sha256": actual}
        except Exception as exc:
            # 回滚本地模型/meta，保留旧模型继续运行
            try:
                prev = local_path.with_name(local_path.name + ".prev")
                if prev.exists():
                    shutil.copy2(prev, local_path)
                    prev.unlink(missing_ok=True)
                elif expected and local_path.is_file() and _cached_sha256(local_path) != expected:
                    local_path.unlink(missing_ok=True)
            except OSError:
                pass
            _set_status(**{err_key: f"模板模型应用失败: {exc}"[:200]})
            log.warning("设备模板模型应用失败(%s): %s", kind, exc)
            results[kind] = {"ok": False, "error": str(exc)[:200]}
    return results


def sync_device_template(force: bool = False) -> dict:
    """拉取服务端按 机型+平台 固化的设备优化模板：落地运行时参数并下载模板模型。

    首次启动（以及之后每次模型更新周期）调用；只有服务端「固化」过的模板才会生效。
    """
    if not CLOUD_URL:
        return {"ok": False, "reason": "未配置云端地址"}
    from . import device_plan, edge_infer

    model = device_plan.device_model()
    plat = edge_infer.platform_name()
    if not model or not plat:
        return {"ok": False, "reason": "无法识别机型或平台"}
    try:
        resp = _session().get(
            f"{CLOUD_URL}/api/label/device/template",
            params={"device_model": model, "platform": plat},
            headers=_headers(), timeout=10,
        )
        resp.raise_for_status()
        tmpl = (resp.json() or {}).get("template")
    except Exception as exc:
        _set_status(template_error=str(exc)[:200])
        log.debug("拉取设备优化模板失败(%s/%s): %s", model, plat, exc)
        return {"ok": False, "reason": "cloud_error", "error": str(exc)[:200]}
    if not tmpl or not isinstance(tmpl, dict) or not isinstance(tmpl.get("config"), dict):
        _set_status(template_error="", template_model=f"{model}/{plat}", template_finalized_at=0.0)
        return {"ok": False, "reason": "no_template"}
    finalized = float(tmpl.get("finalized_at") or 0.0)
    cur_model, cur_plat, cur_fin = device_plan.applied_signature()
    if (not force) and cur_model == model and cur_plat == plat and cur_fin and abs(cur_fin - finalized) < 1e-6:
        _set_status(template_model=f"{model}/{plat}", template_finalized_at=finalized, template_error="")
        return {"ok": True, "changed": False, "finalized_at": finalized}
    cfg = tmpl["config"]
    bundle = {
        "device_model": model,
        "platform": plat,
        "finalized_at": finalized,
        "applied_at": time.time(),
        "note": tmpl.get("note") or "",
        "config": cfg,
        "models_result": {},
    }
    # 先落地运行时参数：模型加载/检测初始化时即可读到模板阈值与档位
    device_plan.save(bundle)
    device_plan.refresh_runtime()
    try:
        from .detector import FAR_CONFIG_PATH

        rt = cfg.get("runtime") if isinstance(cfg.get("runtime"), dict) else {}
        far = rt.get("far") if isinstance(rt, dict) else None
        if isinstance(far, dict):
            FAR_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            FAR_CONFIG_PATH.write_text(
                json.dumps(far if far else {"mode": "off"}, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        log.debug("写入远景补检配置失败: %s", exc)
    results = _apply_template_models(tmpl)
    bundle["models_result"] = results
    device_plan.save(bundle)
    _set_status(template_model=f"{model}/{plat}", template_finalized_at=finalized,
                template_error="", template_applied_at=bundle["applied_at"])
    log.info("设备优化模板已应用：%s/%s（finalized_at=%.0f，模型结果=%s）",
             model, plat, finalized, {k: v.get("ok") for k, v in results.items()})
    return {"ok": True, "changed": True, "finalized_at": finalized, "models": results}


def update_model_now(kind: str | None = None) -> dict:
    """立即下载并热更新模型（kind 为空则更新全部三类）。"""
    if not CLOUD_URL:
        return status()
    with _update_lock:
        _set_status(last_check_ts=time.time())
        # 设备优化模板：已固化模板优先（拉取新模板并下载模板模型）
        try:
            sync_device_template()
        except Exception as exc:
            log.debug("同步设备模板失败: %s", exc)
        from . import device_plan

        tpl_models = device_plan.template_models() if device_plan.has_template() else {}
        for k, local, reload_fn, keys, target in _model_specs():
            if kind and k != kind:
                continue
            tpl_entry = tpl_models.get(k) if isinstance(tpl_models, dict) else None
            if isinstance(tpl_entry, dict) and int(tpl_entry.get("artifact_id") or 0) > 0:
                want_sha = str(tpl_entry.get("sha256") or "")
                local_path = Path(local)
                # 模板模型已落地则不再被云端 active 最新版覆盖；未落地（下载失败）时回退普通同步
                if want_sha and local_path.is_file() and _cached_sha256(local_path) == want_sha:
                    continue
            try:
                _sync_model(k, local, reload_fn, keys, target)
            except Exception as exc:
                # 云端不可达等网络错误不能拖死轮询线程，也不影响本地已有模型继续运行
                log.warning("模型同步失败(%s): %s", k, exc)
        # 模型热更新结束后立即上报最新指纹，服务端可立刻看到新 sha
        report_model_status()
        return status()


def check_model_now() -> dict:
    """检查云端最新激活模型（rec/det/pdet），有新版本则下载并热更新。"""
    return update_model_now()


def _poll_loop() -> None:
    # 启动 10 秒后先自动更新一次；之后按 POLL_SEC（默认 1 小时）自动下载并热更新；
    # 中间按 PEEK_SEC（默认 300，只检查不下载）检查，有新版本就在页面点亮「升级」图标。
    # 本地还缺模型文件时（首次部署 / 云端刚发布对应产物）缩短到 60 秒重试，
    # 发现云端有匹配产物立即自动拉取，不用等下一个全量更新周期。
    _stop.wait(10)
    next_update = 0.0
    while not _stop.is_set():
        if time.time() >= next_update:
            update_model_now()
            if _missing_models():
                next_update = time.time() + min(max(10.0, PEEK_SEC), 60.0)
            else:
                next_update = time.time() + max(10.0, POLL_SEC)
        else:
            check_updates_now()
        if _missing_models():
            _stop.wait(min(max(10.0, PEEK_SEC), 60.0))
        else:
            _stop.wait(max(10.0, PEEK_SEC))


# ---------- 模型指纹上报 ----------

# 权重文件 sha256 缓存：key=(路径, mtime, size)，文件未变化时复用，避免重复整文件哈希
_sha_cache: dict[tuple[str, float, int], str] = {}


def _cached_sha256(path: Path) -> str:
    """带缓存的完整 sha256；文件不存在返回空串。"""
    try:
        st = path.stat()
    except OSError:
        return ""
    key = (str(path), st.st_mtime, st.st_size)
    with _lock:
        cached = _sha_cache.get(key)
    if cached is not None:
        return cached
    try:
        sha = _sha256(path)
    except OSError:
        return ""
    with _lock:
        # 只保留当前有效条目，防止长期运行缓存无限增长
        for k in [k for k in _sha_cache if k[0] == key[0]]:
            _sha_cache.pop(k, None)
        _sha_cache[key] = sha
    return sha


def _local_model_fingerprints() -> dict:
    """实时计算三个本地模型文件的完整 sha256 指纹（det/pdet/rec）。

    按自动判断的后端指向实际落盘文件（torch→.pt/.pth，rknn/onnx→models/rknn/），
    并附带格式/平台/后端字段；文件不存在时 sha256 为空串；version 取当前状态记录。
    """
    targets = _model_targets()
    ver = status()
    version_keys = {
        "det": "det_model_version",
        "pdet": "plate_model_version",
        "rec": "model_version",
    }
    out: dict[str, dict] = {}
    for kind, info in targets.items():
        p = Path(info["path"])
        entry = {
            "model": p.name if p.exists() else "",
            "sha256": _cached_sha256(p) if p.exists() else "",
            "version": ver.get(version_keys[kind]) or "",
            "format": info["format"],
            "backend": info["backend"],
            "platform": info["platform"],
        }
        out[kind] = entry
    return out


def _perf_snapshot() -> dict:
    """本机当前实测耗时/帧率快照（随模型指纹上报，服务端固化模板时作为该硬件参考性能）。"""
    try:
        from .state import state

        _, _, _, st = state.get()
        det = None
        try:
            from . import pipeline as _pipeline_mod

            det = getattr(_pipeline_mod, "_detector", None)
        except Exception:
            det = None
        hw = list(getattr(det, "input_hw", ()) or ())
        w, h = int(st.get("width") or 0), int(st.get("height") or 0)
        return {
            "det_infer_ms": round(float(getattr(det, "last_infer_ms", 0.0) or 0.0), 1),
            "detect_fps": round(float(st.get("detect_fps") or 0.0), 1),
            "fps": round(float(st.get("fps") or 0.0), 1),
            "stream": f"{w}x{h}" if w > 0 and h > 0 else "",
            "model_input": [int(hw[0]), int(hw[1])] if len(hw) == 2 else [],
            "target_count": int(st.get("target_count") or 0),
            "measured_at": time.time(),
        }
    except Exception:
        return {}


def report_model_status() -> bool:
    """向云端上报本机当前加载的模型指纹（POST /api/label/devices/model），失败不抛异常。"""
    if not CLOUD_URL:
        return False
    try:
        info = next(iter(_model_targets().values()))
        from . import device_plan, version

        dev_model = device_plan.device_model()
        app_ver = version.version_string()
        hw: dict = {"device_model": dev_model, "app_version": app_ver}
        try:
            from . import hardware as hw_mod

            prof = hw_mod.profile()
            hw.update({
                "soc": str(prof.get("soc") or ""),
                "npu_cores": int(prof.get("npu_cores") or 0),
                "mem_mb": int(prof.get("mem_total_mb") or 0),
                "device_kind": str(prof.get("device_kind") or ""),
                "profile": str(hw_mod.select_profile() or ""),
            })
        except Exception:
            pass
        body = {
            "device_id": DEVICE_ID,
            "device_model": dev_model,
            "app_version": app_ver,
            "platform": info["platform"],
            "backend": info["backend"],
            "accelerator": info["accelerator"],
            "country": PLATE_COUNTRY,
            "hardware": hw,
            "perf": _perf_snapshot(),
            "models": _local_model_fingerprints(),
        }
        resp = _session().post(f"{CLOUD_URL}/api/label/devices/model", json=body,
                               headers=_headers(), timeout=10)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        _set_status(models_reported_at=time.time(), models_report_error="")
        return True
    except Exception as exc:
        log.debug("上报模型指纹失败: %s", exc)
        _set_status(models_report_error=str(exc)[:200])
        return False


def _model_report_loop() -> None:
    while not _stop.is_set():
        report_model_status()
        _stop.wait(max(30.0, REPORT_SEC))
