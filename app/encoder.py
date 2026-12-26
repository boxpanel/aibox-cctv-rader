# -*- coding: utf-8 -*-
"""H.264 编码（NVENC 优先，退回 libx264）：输出 Annex-B，供浏览器 WebCodecs 解码。

不依赖任何外部转码进程，编码器随进程运行；浏览器不支持 VideoDecoder 时前端会退回 JPEG 通道。
"""
from __future__ import annotations

import logging
from fractions import Fraction

log = logging.getLogger(__name__)

try:
    import av
except Exception:  # pragma: no cover - 未安装时整体退回 JPEG 通道
    av = None


def available() -> bool:
    return av is not None


def _nal_positions(data: bytes):
    out, i = [], 0
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            return out
        out.append(j + 3)
        i = j + 3


def _is_keyframe(data: bytes) -> bool:
    for pos in _nal_positions(data)[:8]:
        if pos < len(data) and (data[pos] & 0x1F) in (5, 7):
            return True
    return False


def _codec_string(data: bytes) -> str:
    """从 SPS 推导 avc1.PPCCLL，WebCodecs 配置需要。"""
    for pos in _nal_positions(data):
        if pos + 6 < len(data) and (data[pos] & 0x1F) == 7:
            return f"avc1.{data[pos + 1]:02X}{data[pos + 2]:02X}{data[pos + 3]:02X}"
    return "avc1.42E01E"


def _bitrate(width: int) -> str:
    if width >= 3600:
        return "24M"
    if width >= 2400:
        return "10M"
    if width >= 1800:
        return "7M"
    return "4M"


class H264Encoder:
    """一帧进、一段 Annex-B 出；时间戳由调用方另行传递。"""

    def __init__(self, width: int, height: int, fps: float = 30.0):
        self.width = width
        self.height = height
        self.fps = max(10.0, min(60.0, float(fps or 30)))
        self.codec = ""
        self._pts = 0
        self.ctx = None
        self.name = ""
        if av is None:
            return
        for name in ("h264_nvenc", "libx264"):
            try:
                ctx = av.CodecContext.create(name, "w")
                ctx.width, ctx.height = width, height
                ctx.pix_fmt = "yuv420p"
                ctx.time_base = Fraction(1, 30)
                ctx.framerate = Fraction(30, 1)
                ctx.bit_rate = 8_000_000
                if name == "h264_nvenc":
                    ctx.options = {"preset": "p1", "tune": "ll", "zerolatency": "1",
                                   "delay": "0", "bf": "0", "g": "30",
                                   "rc": "cbr", "b": _bitrate(width)}
                else:
                    ctx.options = {"preset": "ultrafast", "tune": "zerolatency",
                                   "bf": "0", "g": "30"}
                ctx.open()
                self.ctx, self.name = ctx, name
                log.info("H.264 编码器就绪: %s %dx%d", name, width, height)
                return
            except Exception as exc:
                log.warning("H.264 编码器 %s 不可用: %s", name, exc)
        log.warning("没有可用的 H.264 编码器，将退回 JPEG 通道")

    def encode(self, frame_bgr) -> tuple[bytes, bool, str] | None:
        """返回 (annexb, is_keyframe, codec_string)；失败返回 None。"""
        if self.ctx is None:
            return None
        try:
            vf = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            vf.pts = self._pts
            self._pts += 1
            data = b"".join(bytes(p) for p in self.ctx.encode(vf))
        except Exception as exc:
            log.warning("H.264 编码失败: %s", exc)
            self.ctx = None
            return None
        if not data:
            return None
        if not self.codec:
            self.codec = _codec_string(data)
        return data, _is_keyframe(data), self.codec
