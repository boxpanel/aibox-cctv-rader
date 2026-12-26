# -*- coding: utf-8 -*-
"""网络视频流解析：把网页视频地址解析为可直接读取的流地址（不下载文件）。"""
from __future__ import annotations

import logging
import time
from urllib.parse import urlparse

log = logging.getLogger(__name__)

DIRECT_EXT = {".m3u8", ".mp4", ".flv", ".ts", ".mkv", ".webm", ".mov", ".m4v"}

# 视频直链探测用的请求头：必须和播放器真正打开直链时发的请求完全一致（Range: bytes=0-）。
# googlevideo 会按 Range 返回 403：同一个链接 bytes=0-0 能拿到 206、bytes=0- 却 403，
# 所以探测时不能用小范围 Range 代替，否则会把播放器打不开的链接误判为可用。
PROBE_HEADERS = {
    "Range": "bytes=0-",
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Referer": "https://www.youtube.com/",
}
RESOLVE_ATTEMPTS = 5


def is_direct_stream(url: str) -> bool:
    suffix = urlparse(url).path.lower().rsplit(".", 1)
    return len(suffix) == 2 and f".{suffix[1]}" in DIRECT_EXT


def _probe_stream(url: str, timeout: float = 10.0) -> bool:
    """探测直链是否真能拉到数据：YouTube 偶尔会返回被 googlevideo 直接 403 的签名链接，
    这种链接交给播放器只会报错退出；重新解析一次就会换到新的签名/节点。"""
    try:
        import requests

        resp = requests.get(url, headers=PROBE_HEADERS, stream=True, timeout=timeout)
        ok = resp.status_code in (200, 206)
        if not ok:
            log.info("视频直链探测失败: HTTP %s", resp.status_code)
        resp.close()
        return ok
    except Exception as exc:
        log.info("视频直链探测异常: %s", exc)
        return False


def resolve_stream(url: str, quality: str = "auto") -> tuple[str, str]:
    """返回 (可播放流地址, 标题)。仅解析地址，不下载视频。

    quality 控制解析出的分辨率上限：auto/4k(2160) / 1440p / 1080p / 720p / 480p；
    默认 auto 取最高画质；注意 YouTube 的 H.264(avc1) 最高只有 1080p，选更高会回落到 1080p。
    """
    if is_direct_stream(url):
        return url, ""

    import yt_dlp

    heights = {"auto": 2160, "best": 2160, "4k": 2160, "2160p": 2160, "1440p": 1440,
               "2k": 1440, "1080p": 1080, "720p": 720, "480p": 480}
    max_h = heights.get(str(quality).lower(), 2160)
    min_h = int(max_h * 0.9)
    # 优先 H.264（avc1）：中继模式直接透传给浏览器 WebCodecs，无需转码。
    # 同分辨率下优先 30fps 档位（板端解码/下载帧数减半），但绝不能为了 30fps 降分辨率：
    # 很多 YouTube 1080p/720p 的 avc1 只有 60fps，所以第一条只在接近目标分辨率时才命中。
    fmt = (f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1][dynamic_range=SDR][ext=mp4][fps<=30]/"
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1][fps<=30]/"
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1]/"
           f"bestvideo[height<={max_h}][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
           f"bestvideo[height<={max_h}][vcodec^=avc1]/"
           f"bestvideo[height<={max_h}][dynamic_range=SDR][ext=mp4]/"
           f"bestvideo[height<={max_h}][ext=mp4]/"
           f"bestvideo[height<={max_h}]/best[height<={max_h}]/best")

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": fmt,
    }
    last_err = ""
    for attempt in range(RESOLVE_ATTEMPTS):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            if info.get("entries"):
                info = info["entries"][0]
            direct = info.get("url")
            title = info.get("title") or ""
            if not direct:
                raise RuntimeError("无法解析出可播放的视频流地址")
        except Exception as exc:
            last_err = str(exc)
            if attempt >= 1:  # 解析本身失败（如格式不存在）最多重试 1 次，不必空耗
                raise RuntimeError(last_err) from exc
            log.warning("解析视频地址失败，重试：%s", exc)
            time.sleep(0.5)
            continue

        if _probe_stream(direct):
            log.info("视频流解析完成: %s (%s)", title, info.get("format_id"))
            return direct, title
        last_err = "视频直链被服务器拒绝（403）"
        log.warning("第 %d/%d 次解析出的直链不可用，重新解析...", attempt + 1, RESOLVE_ATTEMPTS)
        time.sleep(0.3)
    raise RuntimeError(f"无法解析出可播放的视频流地址：{last_err}")
