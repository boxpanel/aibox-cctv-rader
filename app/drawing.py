# -*- coding: utf-8 -*-
"""画框标注：检测框、车牌框与中文标签。

中文标签只在很小的 RGBA 贴片上用 PIL 渲染，再叠加到大图上；
其余图元全部用 OpenCV 直接绘制，避免 1080p 全图的 PIL 往返开销。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]
_font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

VEHICLE_COLOR = (143, 214, 0)   # BGR
PERSON_COLOR = (255, 196, 64)   # BGR
SIGN_COLOR = (40, 170, 255)     # BGR
PLATE_COLOR = (0, 208, 255)     # BGR


def _font(size: int):
    if size in _font_cache:
        return _font_cache[size]
    font = None
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def _blend_patch(out: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """把 RGBA 小贴片按 alpha 混合到 BGR 大图上。"""
    h, w = patch.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(out.shape[1], x + w), min(out.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = patch[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
    rgb = sub[:, :, 2::-1].astype(np.float32)  # RGBA -> BGR
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (rgb * alpha + roi * (1.0 - alpha)).astype(np.uint8)


_patch_cache: dict[tuple, np.ndarray] = {}
_PATCH_CACHE_MAX = 512


def _label_patch(text: str, font, fg, bg, pad: int = 4) -> np.ndarray:
    key = (text, fg, bg, pad, getattr(font, "size", id(font)))
    cached = _patch_cache.get(key)
    if cached is not None:
        return cached

    bbox = font.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w, h = tw + pad * 2, th + pad * 2
    patch = Image.new("RGBA", (max(1, w), max(1, h)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    draw.rectangle([0, 0, w - 1, h - 1], fill=bg)
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=fg + (255,))
    result = np.array(patch)
    if len(_patch_cache) > _PATCH_CACHE_MAX:
        _patch_cache.clear()
    _patch_cache[key] = result
    return result


def _label_size(text: str, font, pad: int = 4) -> tuple[int, int]:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0] + pad * 2, bbox[3] - bbox[1] + pad * 2


def draw_annotations(frame, tracks, fps: float = 0.0, scale: float = 1.0):
    """在 BGR 帧上叠加检测结果（原地绘制并返回），调用方需使用独占的帧。

    scale 用于「先把画面缩到显示尺寸、再画框」的场景：检测坐标是按原分辨率算的，
    绘制时统一乘以 scale 对齐到缩放后的画面。
    """
    out = frame
    # 按输出宽度等比放大字号与线宽，保证可读性
    k = max(1.0, frame.shape[1] / 1920.0)
    font_main = _font(int(17 * k))
    font_small = _font(int(13 * k))
    line_w = max(2, int(round(2 * k)))
    coord_scale = 0.4 * k
    coord_th = max(1, int(round(k)))

    for t in tracks:
        x, y, w, h = (int(v * scale) for v in t.bbox)
        if t.cls == "person":
            color = PERSON_COLOR
        elif t.cls in ("traffic light", "stop sign", "road_sign"):
            color = SIGN_COLOR
        else:
            color = VEHICLE_COLOR

        cv2.rectangle(out, (x, y), (x + w, y + h), color, line_w)
        cv2.circle(out, (x + w // 2, y + h // 2), max(3, int(3 * k)), color, -1)

        if t.plate and t.plate_bbox:
            px, py, pw, ph = (int(v * scale) for v in t.plate_bbox)
            cv2.rectangle(out, (px, py), (px + pw, py + ph), PLATE_COLOR, line_w)

    # 标签贴片（中文用 PIL）
    for t in tracks:
        x, y, w, h = (int(v * scale) for v in t.bbox)
        if t.cls == "person":
            color = PERSON_COLOR
        elif t.cls in ("traffic light", "stop sign", "road_sign"):
            color = SIGN_COLOR
        else:
            color = VEHICLE_COLOR

        label = f"{t.label} #{t.id} {t.conf:.1f}"
        _, lh = _label_size(label, font_small)
        _blend_patch(out, _label_patch(label, font_small, (10, 14, 18), color[::-1] + (235,)),
                     x, max(0, y - lh))

        if t.plate and t.plate_bbox:
            px, py, _, _ = (int(v * scale) for v in t.plate_bbox)
            _, plate_lh = _label_size(t.plate, font_main, 3)
            _blend_patch(out, _label_patch(t.plate, font_main, (20, 16, 0),
                                           PLATE_COLOR[::-1] + (240,), 3),
                         px, max(0, py - plate_lh))

        # 坐标文字用 OpenCV 绘制，速度快
        text = f"x{x} y{y} w{w} h{h}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, coord_scale, coord_th)
        tx = int(max(0, min(x, out.shape[1] - tw - 8)))
        ty = int(min(out.shape[0] - th - 8, y + h + 4))
        cv2.rectangle(out, (tx, ty), (tx + tw + 6, ty + th + 6), (10, 14, 18), -1)
        cv2.putText(out, text, (tx + 3, ty + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, coord_scale, (230, 240, 245), coord_th, cv2.LINE_AA)

    # 顶部信息条
    head = f"CCTV RADAR   {time.strftime('%Y-%m-%d %H:%M:%S')}   {fps:.1f} FPS   目标 {len(tracks)}"
    _blend_patch(out, _label_patch(head, font_small, (230, 240, 245), (8, 12, 16, 170), 6), 0, 0)

    return out
