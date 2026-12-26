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


def resolve_stream(url: str, quality: str = "4k") -> tuple[str, str]:
    """返回 (可播放流地址, 标题)。仅解析地址，不下载视频。"""
    if is_direct_stream(url):
        return url, ""

    import yt_dlp

    # 优先 H.264（avc1）：中继模式直接透传给浏览器 WebCodecs，无需转码；
    # 优先 30fps 档位：板端解码/下载帧数减半，检测帧率更稳（60fps 作为兜底）
    if quality == "4k":
        fmt = ("bestvideo[height<=2160][vcodec^=avc1][dynamic_range=SDR][ext=mp4][fps<=30]/"
               "bestvideo[height<=2160][vcodec^=avc1][fps<=30]/"
               "bestvideo[height<=2160][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
               "bestvideo[height<=2160][vcodec^=avc1]/"
               "bestvideo[height<=2160][dynamic_range=SDR][ext=mp4]/"
               "bestvideo[height<=2160][ext=mp4]/bestvideo[height<=2160]/best")
    elif quality == "1440p":
        fmt = ("bestvideo[height<=1440][vcodec^=avc1][dynamic_range=SDR][ext=mp4][fps<=30]/"
               "bestvideo[height<=1440][vcodec^=avc1][fps<=30]/"
               "bestvideo[height<=1440][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
               "bestvideo[height<=1440][vcodec^=avc1]/"
               "bestvideo[height<=1440][dynamic_range=SDR][ext=mp4]/"
               "bestvideo[height<=1440][ext=mp4]/bestvideo[height<=1440]/best")
    else:
        fmt = ("bestvideo[height<=1080][vcodec^=avc1][dynamic_range=SDR][ext=mp4][fps<=30]/"
               "bestvideo[height<=1080][vcodec^=avc1][fps<=30]/"
               "bestvideo[height<=1080][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
               "bestvideo[height<=1080][vcodec^=avc1]/"
               "bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]/best")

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
