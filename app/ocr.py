# -*- coding: utf-8 -*-
"""车牌识别入口：优先专用车牌模型（YOLOv8 检测 + CRNN 识别），
模型不可用时回退 RapidOCR/EasyOCR 通用文字识别。

专用模型在 app/plate.py，权重在 models/ 下；通用 OCR 只作为兜底，
避免模型缺失时完全失去车牌功能。"""
from __future__ import annotations

import logging
import os
import re
import threading
import time

import cv2

from .timing import SegmentTimer

log = logging.getLogger(__name__)
_timer = SegmentTimer("OCR")

_engine = None
_engine_kind = ""
_engine_failed = False
_lock = threading.Lock()
# 通用 OCR 推理串行化：OCR 线程与高清样本上报线程可能同时触发兜底识别
_infer_lock = threading.Lock()

# 蓝牌/黄牌：省份简称 + 字母 + 5~6 位字母数字；新能源 8 位
PLATE_RE = re.compile(r"^[\u4e00-\u9fa5][A-Z][A-Z0-9]{4,6}$")

# 合法车牌汉字：省份简称 + 挂/学/警/领/使
PLATE_CHINESE = set("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳台挂学警领使")

# 输入长边归一化尺寸：车牌字符太小读不出，太大又拖慢检测
OCR_LONG_SIDE = 640


def _generic_ocr_enabled() -> bool:
    """通用 OCR（RapidOCR/EasyOCR，CPU）兜底开关：CCTV_OCR_GENERIC=0/off 关闭。

    RapidOCR 在 CPU 上每次兜底要几百毫秒且会在 Python 层反复占用 GIL，多车并发时
    会把检测线程的跟踪/快照拖慢、4K 检测帧率从 60 掉到 50 附近；专用车牌模型可用时
    可按需关闭，或由调用方控制兜底频率。
    """
    return str(os.environ.get("CCTV_OCR_GENERIC", "1")).strip().lower() not in (
        "0", "off", "false", "no")


def _looks_like_plate(text: str) -> bool:
    """车牌形态判断。允许缺省份汉字的局部结果（如 V269桂），但排除车型尾标（GLC260）。"""
    if PLATE_RE.match(text):
        return True
    if not 5 <= len(text) <= 8:
        return False
    digits = sum(ch.isdigit() for ch in text)
    letters = sum("A" <= ch <= "Z" for ch in text)
    chinese = sum("\u4e00" <= ch <= "\u9fa5" for ch in text)
    # 车牌最多一个汉字（省份或「挂/学/警」），「限速100」这类贴字会被排除
    if chinese > 1 or digits < 3:
        return False
    if chinese == 1:
        # 汉字必须是合法车牌汉字，避免「电250019」这类误读
        return any(ch in PLATE_CHINESE for ch in text)
    # 没有汉字时多半漏读了省份：要求字母开头且数字不少于 4 位
    return letters >= 1 and text[0].isalpha() and digits >= 4


def ocr_available() -> bool:
    return _engine is not None or not _engine_failed


def _gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _get_engine():
    global _engine, _engine_kind, _engine_failed
    if _engine is not None or _engine_failed:
        return _engine
    with _lock:
        if _engine is not None or _engine_failed:
            return _engine
        try:
            from rapidocr_onnxruntime import RapidOCR
            _engine = RapidOCR(
                det_limit_side_len=OCR_LONG_SIDE,
                det_limit_type="max",
                use_cls=False,
                intra_op_num_threads=4,
            )
            _engine_kind = "rapid"
            log.info("OCR 初始化完成（RapidOCR / PP-OCRv4）")
        except Exception as exc:
            log.warning("RapidOCR 不可用，回退 EasyOCR: %s", exc)
            try:
                import easyocr
                _engine = easyocr.Reader(["ch_sim", "en"], gpu=_gpu_available(), verbose=False)
                _engine_kind = "easy"
                log.info("OCR 初始化完成（EasyOCR）")
            except Exception as exc2:  # 模型下载失败时降级：只画框，不识别文字
                _engine_failed = True
                log.warning("OCR 初始化失败，车牌将只标注位置: %s", exc2)
    return _engine


def warmup(block: bool = False) -> None:
    """预热 OCR。

    block=True 时同步等到模型就绪：RapidOCR 与车牌模型加载会长时间占用
    CPU / 磁盘，若和检测并行会把检测帧率压到 1~2 FPS，看起来就是“框跟不上”。
    """
    if block:
        _warm()
        return
    threading.Thread(target=_warm, daemon=True).start()


def _warm() -> None:
    _get_engine()
    try:
        from . import plate as plate_mod
        plate_mod._get()
        if plate_mod.USE_SR:
            from . import sr as sr_mod
            sr_mod._get()
    except Exception as exc:
        log.debug("车牌模型预热失败: %s", exc)


def _readtext(img):
    with _infer_lock:
        if _engine_kind == "rapid":
            results, _ = _engine(img)
            return results or []
        return _engine.readtext(img, detail=1, paragraph=False)


def extract_region(frame, bbox):
    """裁出整车区域（带少量边距），返回 (crop, (x0, y0))。

    车牌可能在车头/车尾任意高度，所以先取整车交给车牌检测器定位，
    通用 OCR 兜底时再只用下半区。
    """
    x, y, w, h = (int(v) for v in bbox)
    fh, fw = frame.shape[:2]
    # 边距稍大一些，避免快车/检测框贴边把车牌裁掉
    pad_x = int(w * 0.10)
    pad_y = int(h * 0.12)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(fw, x + w + pad_x)
    y1 = min(fh, y + h + pad_y)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return None, (0, 0)
    return crop.copy(), (x0, y0)


def _merge_boxes(results):
    """把同一行相邻的识别框合并成一条：OCR 常把「粤B」和「12345」拆成两个框，
    单独判断任何一半都不像车牌，拼起来才成立。返回 (box, text, conf)，与引擎顺序一致。"""
    items = []
    for box, text, conf in results:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        items.append({
            "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),
            "text": str(text), "conf": float(conf),
        })
    if not items:
        return []

    # 按垂直重叠聚成行
    rows = []
    for it in sorted(items, key=lambda d: d["y0"]):
        for row in rows:
            overlap = min(row["y1"], it["y1"]) - max(row["y0"], it["y0"])
            shorter = min(row["y1"] - row["y0"], it["y1"] - it["y0"])
            if shorter > 0 and overlap / shorter > 0.5:
                row["items"].append(it)
                row["y0"] = min(row["y0"], it["y0"])
                row["y1"] = max(row["y1"], it["y1"])
                break
        else:
            rows.append({"y0": it["y0"], "y1": it["y1"], "items": [it]})

    merged = []
    for row in rows:
        seq = sorted(row["items"], key=lambda d: d["x0"])
        row_h = max(1.0, row["y1"] - row["y0"])
        group = [seq[0]]
        for it in seq[1:]:
            if it["x0"] - group[-1]["x1"] <= row_h * 2.5:
                group.append(it)
            else:
                if len(group) > 1:
                    merged.append(group)
                group = [it]
        if len(group) > 1:
            merged.append(group)

    out = []
    for g in merged:
        text = "".join(x["text"] for x in g)
        conf = sum(x["conf"] for x in g) / len(g)
        box = [
            (g[0]["x0"], g[0]["y0"]), (g[-1]["x1"], g[0]["y0"]),
            (g[-1]["x1"], g[-1]["y1"]), (g[0]["x0"], g[-1]["y1"]),
        ]
        out.append((box, text, conf))
    return out


def _plate_roi(crop, box):
    """按 OCR 框从区域里裁出车牌小图（带少量边距），返回原分辨率图像。"""
    h, w = crop.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = max(2.0, (x2 - x1) * 0.06)
    pad_y = max(2.0, (y2 - y1) * 0.18)
    x1 = max(0, int(x1 - pad_x))
    x2 = min(w, int(x2 + pad_x))
    y1 = max(0, int(y1 - pad_y))
    y2 = min(h, int(y2 + pad_y))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return crop[y1:y2, x1:x2]


def _plate_preview(crop, box) -> bytes:
    """裁出车牌小图并放大，作为卡片里的预览图（JPEG 字节）。"""
    img = _plate_roi(crop, box)
    if img is None:
        return b""
    scale = min(6.0, max(1.0, 300.0 / img.shape[1]))
    if scale > 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok else b""


def _plate_native(crop, box) -> bytes:
    """车牌原分辨率裁剪（不放大），作为最高画质标注样本上传。"""
    img = _plate_roi(crop, box)
    if img is None:
        return b""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes() if ok else b""


def _plate_crop_from_bbox(crop, bbox, offset):
    """按车牌检测框从车辆区域裁出车牌小图（带少量边距），供通用 OCR 兜底。"""
    x, y, w, h = (float(v) for v in bbox)
    ox, oy = offset
    x1 = int(x - ox - w * 0.08)
    y1 = int(y - oy - h * 0.18)
    x2 = int(x - ox + w * 1.08)
    y2 = int(y - oy + h * 1.18)
    fh, fw = crop.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return crop[y1:y2, x1:x2].copy(), (ox + x1, oy + y1)


def read_plate_crop(crop, offset, min_conf: float = 0.3, hint=None, locate_only: bool = False,
                    fd_ctx=None):
    """对车辆区域做车牌识别：先定位车牌，再识别文字。

    hint 为上一轮定位到的车牌框（整帧坐标）：先用它做一次单帧 CRNN 快速
    识别，通过就不再重跑车牌检测；否则走完整流程。
    locate_only=True：只刷新车牌位置（已读好车牌，车身框缩放/视角变化时用），
    只跑车牌检测不跑 CRNN，返回带 det_conf 的纯位置结果（text 为空）。
    fd_ctx 非空时（NV12 fd 零拷贝源帧）车牌定位可用 RGA 直接裁帧 fd。
    车牌模型没读出高置信度有效号码时，用通用 OCR 兜底（优先在检测到的
    车牌小图上识别，再退回车辆下半区）；仍然读不出，就把检测到的车牌
    位置返回（前端可以先画出车牌框）。
    """
    if crop is None or crop.size == 0:
        return None

    if locate_only:
        t0 = time.perf_counter()
        cands = []
        try:
            from . import plate as plate_mod
            cands = plate_mod.locate_crop(crop, offset, fd_ctx=fd_ctx)
        except Exception as exc:
            log.warning("车牌位置刷新失败: %s", exc)
        _timer.add("专用模型", time.perf_counter() - t0)
        if not cands:
            return None
        best = cands[0]
        _timer.add("入口总耗时", time.perf_counter() - t0)
        return {
            "text": "",
            "ok": False,
            "valid": False,
            "conf": 0.0,
            "det_conf": float(best.get("det_conf") or 0.0),
            "bbox": [round(float(v), 1) for v in best["bbox"]],
            "quad": best.get("quad"),
            "image": b"",
            "raw_image": b"",
            "color": "",
        }

    t0 = time.perf_counter()
    hint_bbox, hint_quad = hint, None
    if isinstance(hint, dict):
        hint_bbox = hint.get("bbox")
        hint_quad = hint.get("quad")
    hint_res = None
    if hint_bbox is not None:
        try:
            from . import plate as plate_mod
            hint_res = plate_mod.recognize_plate_box(
                crop, hint_bbox, offset, quad=hint_quad
            )
        except Exception as exc:
            log.warning("复用框识别失败: %s", exc)
        if hint_res and hint_res.get("valid"):
            _timer.add("入口总耗时", time.perf_counter() - t0)
            # 复用框命中时不会走 recognize_crop，这里补写定位状态供难例上报判断
            try:
                from . import plate as plate_mod
                plate_mod.set_last_status(located=True, decoded=True)
            except Exception:
                pass
            best = hint_res
            return {
                "text": best["text"],
                "ok": True,
                "valid": True,
                "conf": best["conf"],
                # 复用旧框识别：位置不是本轮重新定位的结果，不能拿它重置位置新鲜度
                "from_hint": True,
                "bbox": [round(float(v), 1) for v in best["bbox"]],
                "quad": best.get("quad"),
                "image": best.get("image") or b"",
                "raw_image": best.get("raw_image") or b"",
                "color": best.get("color", ""),
            }

    t1 = time.perf_counter()
    try:
        from . import plate as plate_mod
        results = plate_mod.recognize_crop(crop, offset, fd_ctx=fd_ctx)
    except Exception as exc:
        log.warning("车牌模型识别失败: %s", exc)
        results = []
    _timer.add("专用模型", time.perf_counter() - t1)
    if hint_res and hint_res.get("ok"):
        results = [hint_res] + results

    valid = [r for r in results if r.get("valid")]
    if valid:
        best = valid[0]
        _timer.add("入口总耗时", time.perf_counter() - t0)
        return {
            "text": best["text"],
            "ok": True,
            "valid": True,
            "conf": best["conf"],
            "bbox": [round(float(v), 1) for v in best["bbox"]],
            "quad": best.get("quad"),
            "image": best.get("image") or b"",
            "raw_image": best.get("raw_image") or b"",
            "color": best.get("color", ""),
        }

    # 专用模型没给出高置信度合法结果（脏污/灰雾/模糊车牌常见）：通用 OCR 兜底。
    # 优先在车牌检测框裁出的小图上识别，字更大、背景更干净；否则退回车辆下半区。
    ocr_res = None
    t1 = time.perf_counter()
    if _generic_ocr_enabled():
        for r in results[:1]:
            if not r.get("bbox"):
                continue
            sub = _plate_crop_from_bbox(crop, r["bbox"], offset)
            if sub is None:
                continue
            ocr_res = _read_plate_crop_ocr(sub[0], sub[1], min_conf)
        if ocr_res is None or not ocr_res.get("valid"):
            y0 = int(crop.shape[0] * 0.45)
            cand = _read_plate_crop_ocr(
                crop[y0:, :], (offset[0], offset[1] + y0), min_conf
            )
            if cand and (
                ocr_res is None
                or (cand.get("valid"), cand["conf"]) > (ocr_res.get("valid"), ocr_res["conf"])
            ):
                ocr_res = cand
        _timer.add("通用OCR", time.perf_counter() - t1)

    ok_results = [r for r in results if r.get("ok")]
    if ok_results:
        best = ok_results[0]
        _timer.add("入口总耗时", time.perf_counter() - t0)
        if ocr_res and ocr_res.get("valid") and not best.get("valid"):
            return ocr_res
        return {
            "text": best["text"],
            "ok": True,
            "valid": bool(best.get("valid")),
            "conf": best["conf"],
            "bbox": [round(float(v), 1) for v in best["bbox"]],
            "quad": best.get("quad"),
            "image": best.get("image") or b"",
            "raw_image": best.get("raw_image") or b"",
            "color": best.get("color", ""),
        }

    if ocr_res:
        _timer.add("入口总耗时", time.perf_counter() - t0)
        return ocr_res

    if results:
        r = results[0]
        _timer.add("入口总耗时", time.perf_counter() - t0)
        return {
            "text": "",
            "ok": False,
            "valid": False,
            "conf": 0.0,
            "det_conf": float(r.get("det_conf") or 0.0),
            "bbox": [round(float(v), 1) for v in r["bbox"]],
            "quad": r.get("quad"),
            "image": r.get("image") or b"",
            "raw_image": r.get("raw_image") or b"",
            "color": r.get("color", ""),
        }
    log.info("车牌未定位: 车辆区域 %dx%d，检测与通用 OCR 均无结果", crop.shape[1], crop.shape[0])
    _timer.add("入口总耗时", time.perf_counter() - t0)
    return None


def _read_plate_crop_ocr(crop, offset, min_conf: float = 0.3):
    """对已裁剪的区域做 OCR，offset 用于把车牌框还原到整帧坐标。"""
    engine = _get_engine()
    if engine is None or crop is None or crop.size == 0:
        return None
    x0, y0 = offset
    h, w = crop.shape[:2]
    if w < 8 or h < 8:
        return None
    orig = crop

    # 长边统一到固定尺寸：小图放大提升小字识别率，大图缩小控制耗时
    scale = OCR_LONG_SIDE / max(h, w)
    if abs(scale - 1.0) > 0.05:
        crop = cv2.resize(
            crop, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )

    try:
        results = _readtext(crop)
    except Exception as exc:
        log.debug("OCR 推理失败: %s", exc)
        return None
    if not results:
        return None

    best = None
    for box, text, conf in list(results) + _merge_boxes(results):
        clean = re.sub(r"[^A-Z0-9\u4e00-\u9fa5]", "", str(text).upper())
        conf = float(conf)
        if not _looks_like_plate(clean) or conf < min_conf:
            continue
        score = conf + (0.6 if PLATE_RE.match(clean) else 0.0)
        if best is None or score > best[0]:
            xs = [float(p[0]) / scale for p in box]
            ys = [float(p[1]) / scale for p in box]
            cx1, cy1, cx2, cy2 = min(xs), min(ys), max(xs), max(ys)
            best = (
                score, clean, conf,
                [cx1 + x0, cy1 + y0, cx2 - cx1, cy2 - cy1],
                (cx1, cy1, cx2, cy2),
            )

    if best is None:
        return None
    return {
        "text": best[1],
        "ok": True,
        "valid": bool(PLATE_RE.match(best[1])) and best[2] >= 0.55,
        "conf": round(best[2], 3),
        "bbox": [round(float(v), 1) for v in best[3]],
        "image": _plate_preview(orig, best[4]),
        "raw_image": _plate_native(orig, best[4]),
    }


def read_plate(frame, bbox, min_conf: float = 0.3):
    """frame: BGR 图像；bbox: [x, y, w, h]。返回 dict 或 None。"""
    crop, offset = extract_region(frame, bbox)
    return read_plate_crop(crop, offset, min_conf)
