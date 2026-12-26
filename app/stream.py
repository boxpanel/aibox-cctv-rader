# -*- coding: utf-8 -*-
"""网络视频流解析：把网页视频地址解析为可直接读取的流地址（不下载文件）。"""
from __future__ import annotations

import logging
from urllib.parse import urlparse

log = logging.getLogger(__name__)

DIRECT_EXT = {".m3u8", ".mp4", ".flv", ".ts", ".mkv", ".webm", ".mov", ".m4v"}


def is_direct_stream(url: str) -> bool:
    suffix = urlparse(url).path.lower().rsplit(".", 1)
    return len(suffix) == 2 and f".{suffix[1]}" in DIRECT_EXT


def resolve_stream(url: str, quality: str = "1080p") -> tuple[str, str]:
    """返回 (可播放流地址, 标题)。仅解析地址，不下载视频。

    quality 控制解析出的分辨率上限：4k(2160) / 1440p / 1080p / 720p / 480p；
    注意 YouTube 的 H.264(avc1) 最高只有 1080p，选 4k/1440p 会回落到 1080p。
    """
    if is_direct_stream(url):
        return url, ""

    import yt_dlp

    heights = {"4k": 2160, "2160p": 2160, "1440p": 1440, "2k": 1440,
               "1080p": 1080, "720p": 720, "480p": 480}
    max_h = heights.get(str(quality).lower(), 1080)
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
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if info.get("entries"):
        info = info["entries"][0]
    direct = info.get("url")
    if not direct:
        raise RuntimeError("无法解析出可播放的视频流地址")
    title = info.get("title") or ""
    log.info("视频流解析完成: %s (%s)", title, info.get("format_id"))
    return direct, title
