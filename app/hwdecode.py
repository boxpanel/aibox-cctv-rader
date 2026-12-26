# -*- coding: utf-8 -*-
"""Rockchip 硬件解码（RKMPP / ffmpeg-rockchip）：用 RK3568/RK3588 的 VPU 解 H.264/H.265。

依赖 `pyav-rkmpp`（pip install pyav-rkmpp，import 名仍是 av），wheel 自带
ffmpeg-rockchip 与 librockchip_mpp/librga。未安装、内核无 MPP 设备节点或解码失败时
`available()`/`open_hw_capture()` 返回不可用，调用方自动回退 OpenCV 软解，不影响其他平台。

环境变量：
    CCTV_HWDECODE=0    强制关闭硬件解码（排查用）
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

# 网络视频直链（googlevideo 等）要求的请求头：不带 Range 会直接 403
WEB_HEADERS = (
    "Range: bytes=0-\r\n"
    "User-Agent: Mozilla/5.0 (X11) AppleWebKit/537.36 Chrome/124.0 Safari/537.36\r\n"
    "Referer: https://www.youtube.com/\r\n"
)

_DECODERS = {"h264": "h264_rkmpp", "hevc": "hevc_rkmpp", "h265": "hevc_rkmpp",
             "vp9": "vp9_rkmpp"}
# Rockchip BSP 内核的 MPP 设备节点
_MPP_DEVICES = ("/dev/mpp_service", "/dev/mpp_service_ext", "/dev/rkvdec", "/dev/vpu_service")

_avail: bool | None = None


def _disabled() -> bool:
    return os.getenv("CCTV_HWDECODE", "1").strip().lower() in ("0", "off", "false", "no")


def available() -> bool:
    """当前环境是否可用 RKMPP 硬件解码（探测一次后缓存）。"""
    global _avail
    if _avail is not None:
        return _avail
    _avail = False
    if _disabled():
        return False
    try:
        import av  # noqa: F401  需要装的是 pyav-rkmpp（提供 rkmpp 设备与 *_rkmpp 解码器）
        from av.codec.hwaccel import hwdevices_available

        if "rkmpp" not in (hwdevices_available() or []):
            return False
        if not any(os.path.exists(p) for p in _MPP_DEVICES):
            log.info("未发现 MPP 设备节点（%s），硬件解码不可用", "/".join(_MPP_DEVICES))
            return False
        _avail = True
        log.info("硬件解码可用：RKMPP（av %s，解码器 h264_rkmpp / hevc_rkmpp）",
                 getattr(av, "__version__", "?"))
    except Exception as exc:
        log.debug("RKMPP 硬件解码不可用: %s", exc)
    return _avail


def hw_owned_enabled() -> bool:
    """解码帧是否留在设备内存（按需下载）。默认开；CCTV_HW_OWNED=0 可退回每帧自动下载。"""
    return os.getenv("CCTV_HW_OWNED", "1").strip().lower() not in ("0", "off", "false", "no")


def _make_hwaccel(owned: bool | None = None):
    from av.codec.hwaccel import HWAccel

    # is_hw_owned=True：解码帧留在设备内存（DRM_PRIME），只有真正要转 BGR（检测取帧 / OCR 裁图）
    # 时才下载到系统内存。4K60 VP9 每帧都自动下载 ≈ 12MB×60 ≈ 750MB/s 内存拷贝，会把 CPU
    # 吃满、把 RKNN 推理从 ~350ms 拖慢到 600~850ms（检测只剩 1.2 FPS）。
    if owned is None:
        owned = hw_owned_enabled()
    return HWAccel("rkmpp", allow_software_fallback=False, is_hw_owned=owned)


def av_options(source: str, source_type: str = "") -> dict:
    """按源构造 PyAV/FFmpeg 打开参数（TLS 证书、RTSP、web 请求头）。"""
    low = str(source or "").lower()
    options: dict = {}
    if source_type == "rtsp" or low.startswith(("rtsp://", "rtsps://")):
        options["rtsp_transport"] = "tcp"
        options["stimeout"] = "5000000"
    if low.startswith(("https://", "rtsps://", "rtmps://")):
        try:
            import certifi

            # 板端系统 CA 包可能偏旧，用 pip 自带的较新 certifi（仍正常校验证书）
            options["ca_file"] = certifi.where()
        except Exception:
            pass
    if source_type == "web" and low.startswith(("http://", "https://")):
        options["headers"] = WEB_HEADERS
    return options


def make_decoder(codec_name: str, owned: bool | None = None):
    """创建 RKMPP 硬解 CodecContext（codec_name: h264/hevc/vp9）；不可用返回 None。"""
    if not available():
        return None
    dec = _DECODERS.get(str(codec_name or "").lower())
    if not dec:
        return None
    import av

    ctx = av.CodecContext.create(dec, "r", hwaccel=_make_hwaccel(owned))
    codec = getattr(ctx, "codec", None)
    if codec is None or (codec.name or "").lower() != dec:
        raise RuntimeError(f"RKMPP 解码器不可用: {dec}")
    return ctx


class HwCapture:
    """RKMPP 硬件解码视频源，接口兼容 cv2.VideoCapture 的常用调用（read/isOpened/get/set/release）。"""

    def __init__(self, source: str, source_type: str = ""):
        import av

        self._source = source
        self._container = None
        self._stream = None
        self._iter = None
        self._fps = 0.0
        self._opened = False
        options = av_options(source, source_type)

        # 先探测编码类型，再按编码选对应硬解器重新打开输入
        probe = av.open(source, options=options or None)
        try:
            streams = [s for s in probe.streams if s.type == "video"]
            if not streams:
                raise RuntimeError("输入源没有视频流")
            vstream = streams[0]
            codec_name = (vstream.codec_context.name or "").lower()
            try:
                self._fps = float(vstream.average_rate) if vstream.average_rate else 0.0
            except Exception:
                self._fps = 0.0
        finally:
            probe.close()
        decoder = _DECODERS.get(codec_name)
        if not decoder:
            raise RuntimeError(f"硬解不支持该编码: {codec_name or '未知'}")

        container = av.open(
            source,
            options=options or None,
            hwaccel=_make_hwaccel(False),  # HwCapture 逐帧读成 BGR，直接下载更直接
            video_decoder=decoder,
        )
        stream = container.streams.video[0]
        got = (stream.codec_context.codec.name or "").lower()
        if got != decoder:
            container.close()
            raise RuntimeError(f"硬解器未生效: 期望 {decoder}，实际 {got}")
        self._container = container
        self._stream = stream
        self._opened = True
        log.info("硬解已打开视频源: %s（%s）", str(source)[:96], decoder)

    def isOpened(self) -> bool:
        return self._opened

    def set(self, *args, **kwargs) -> bool:
        return True

    def get(self, prop, default=0.0):
        try:
            import cv2

            if prop == cv2.CAP_PROP_FPS:
                return self._fps if self._fps > 0 else 30.0
            if self._stream is not None:
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return float(self._stream.codec_context.width or 0)
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return float(self._stream.codec_context.height or 0)
        except Exception:
            pass
        return default

    def read(self):
        if not self._opened or self._container is None:
            return False, None
        try:
            if self._iter is None:
                self._iter = self._container.decode(self._stream)
            frame = next(self._iter)
        except StopIteration:
            return False, None
        except Exception as exc:
            log.warning("硬件解码读帧失败: %s", exc)
            return False, None
        try:
            arr = frame.to_ndarray(format="bgr24")
        except Exception:
            try:
                arr = frame.reformat(format="bgr24").to_ndarray()
            except Exception as exc:
                log.warning("硬解帧转 BGR 失败: %s", exc)
                return False, None
        return True, arr

    def release(self) -> None:
        self._opened = False
        self._iter = None
        container, self._container = self._container, None
        self._stream = None
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def open_hw_capture(source: str, source_type: str = ""):
    """尝试用 RKMPP 硬解打开视频源；不支持/失败返回 None（调用方回退 OpenCV 软解）。"""
    if not available():
        return None
    try:
        return HwCapture(source, source_type)
    except Exception as exc:
        log.warning("硬件解码打开失败，回退软解: %s", exc)
        return None
