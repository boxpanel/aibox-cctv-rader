# -*- coding: utf-8 -*-
"""网络视频流解析：把网页视频地址解析为可直接读取的流地址（不下载文件）。"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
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


def _ytdlp_extra_opts() -> dict:
    """YouTube 人机校验/受限网络的兜底配置：cookies 文件与代理。

    - cookies：环境变量 CCTV_YTDLP_COOKIES 指定的路径，或项目根目录 cookies.txt
      （Netscape 格式，浏览器插件导出 YouTube 登录态即可绕过 "Sign in to confirm
      you're not a bot"）；
    - 代理：环境变量 CCTV_YTDLP_PROXY（如 http://127.0.0.1:7890 / socks5://...）。
    """
    extra: dict = {}
    cand = []
    env_cookie = (os.environ.get("CCTV_YTDLP_COOKIES") or "").strip()
    if env_cookie:
        cand.append(env_cookie)
    base = Path(__file__).resolve().parent.parent
    cand += [str(base / "cookies.txt"), str(base / "youtube_cookies.txt")]
    for p in cand:
        try:
            if p and Path(p).is_file() and Path(p).stat().st_size > 0:
                extra["cookiefile"] = p
                break
        except OSError:
            continue
    proxy = (os.environ.get("CCTV_YTDLP_PROXY") or "").strip()
    if proxy:
        extra["proxy"] = proxy
    return extra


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


def _vp9_codec_string(height: int) -> str:
    """按分辨率给出 WebCodecs 5 段式 VP9 codec 串（vp09.00.LL.08，8bit Profile0）。"""
    if height >= 2160:
        level = "51"
    elif height >= 1440:
        level = "50"
    elif height >= 1080:
        level = "41"
    elif height >= 720:
        level = "31"
    else:
        level = "30"
    return f"vp09.00.{level}.08"


_QUALITY_HEIGHTS = {"auto": 2160, "best": 2160, "4k": 2160, "2160p": 2160, "1440p": 1440,
                    "2k": 1440, "1080p": 1080, "720p": 720, "480p": 480}


def quality_height(quality: str) -> int:
    """把画质档位名换算成最大高度（未知值按 auto=2160）。"""
    return _QUALITY_HEIGHTS.get(str(quality).lower(), 2160)


def _extract_info(url: str, quality: str, prefer_av1: bool = False) -> tuple[dict, str, str, str]:
    """解析视频地址，返回 (yt-dlp info, 可播放直链, 标题, WebCodecs codec 串)。

    prefer_av1=True（检测走独立低清流、主码流只透传不解码）时，高于 1080p 优先选
    AV1（mp4 av01）：多数独显/核显对 AV1 4K 是硬件解码（Chrome mediaCapabilities
    powerEfficient=true），而 VP9 4K 很多机器只能软解，上屏帧率会随画面复杂度波动。
    """
    if is_direct_stream(url):
        return {}, url, "", ""

    import yt_dlp

    max_h = quality_height(quality)
    min_h = int(max_h * 0.9)
    # 高于 1080p 的档位优先 AV1/VP9：只取直链（mp4 的 vp09 是 HLS 清单地址，稳定性差
    # 且需要 FFmpeg 走 HLS 解析），没有 2K/4K 时自动回落到下面的 H.264 链（≤1080p）
    hi = ""
    if max_h > 1080:
        if prefer_av1:
            hi += f"bestvideo[height<={max_h}][height>1080][vcodec^=av01][ext=mp4]/"
        hi += (f"bestvideo[height<={max_h}][height>1080][ext=webm][vcodec^=vp9]/"
               f"bestvideo[height<={max_h}][height>1080][vcodec^=vp09][ext=mp4]/")
    # 1080p 及以下优先 H.264（avc1）：RK3568/浏览器都硬解，负载最低。
    # 同分辨率下优先 30fps 档位（板端解码/下载帧数减半），但绝不能为了 30fps 降分辨率：
    # 很多 YouTube 1080p/720p 的 avc1 只有 60fps，所以第一条只在接近目标分辨率时才命中。
    fmt = (hi +
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1][dynamic_range=SDR][ext=mp4][fps<=30]/"
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1][fps<=30]/"
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
           f"bestvideo[height<={max_h}][height>={min_h}][vcodec^=avc1]/"
           f"bestvideo[height<={max_h}][vcodec^=avc1][dynamic_range=SDR][ext=mp4]/"
           f"bestvideo[height<={max_h}][vcodec^=avc1]/"
           f"bestvideo[height<={max_h}][ext=webm][vcodec^=vp9]/"
           f"bestvideo[height<={max_h}][dynamic_range=SDR][ext=mp4]/"
           f"bestvideo[height<={max_h}][ext=mp4]/"
           f"bestvideo[height<={max_h}]/best[height<={max_h}]/best")

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": fmt,
        **_ytdlp_extra_opts(),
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
            if "not a bot" in last_err or "Sign in to confirm" in last_err:
                raise RuntimeError(
                    last_err + "\n（YouTube 对当前出口 IP 触发人机校验：稍后重试，"
                    "或放置 cookies.txt / 设置 CCTV_YTDLP_PROXY）") from exc
            if attempt >= 1:  # 解析本身失败（如格式不存在）最多重试 1 次，不必空耗
                raise RuntimeError(last_err) from exc
            log.warning("解析视频地址失败，重试：%s", exc)
            time.sleep(0.5)
            continue

        if _probe_stream(direct):
            vcodec = str(info.get("vcodec") or "")
            if vcodec in ("vp9", "vp09"):
                # webm 格式 yt-dlp 只给 "vp9"，WebCodecs 需要完整的 vp09.00.LL.08
                vcodec = _vp9_codec_string(int(info.get("height") or 0))
            log.info("视频流解析完成: %s (%s %s %sx%s vcodec=%s)", title, info.get("format_id"),
                     info.get("ext"), info.get("width"), info.get("height"), vcodec)
            return info, direct, title, vcodec
        last_err = "视频直链被服务器拒绝（403）"
        log.warning("第 %d/%d 次解析出的直链不可用，重新解析...", attempt + 1, RESOLVE_ATTEMPTS)
        time.sleep(0.3)
    raise RuntimeError(f"无法解析出可播放的视频流地址：{last_err}")


def resolve_stream(url: str, quality: str = "auto") -> tuple[str, str, str]:
    """返回 (可播放流地址, 标题, 浏览器 WebCodecs codec 串)。仅解析地址，不下载视频。

    quality 控制解析出的分辨率上限：auto/4k(2160) / 1440p / 1080p / 720p / 480p。
    auto 取最高画质：YouTube 的 H.264(avc1) 最高只有 1080p，2K/4K 只有 VP9/AV1；
    RK3568 VPU 支持 VP9 硬件解码（不支持 AV1），浏览器 WebCodecs 也能解 VP9，
    所以高于 1080p 时优先选直链 webm 的 VP9，没有更高分辨率再回落 H.264 1080p。
    """
    _info, direct, title, vcodec = _extract_info(url, quality)
    return direct, title, vcodec


def pick_detect_url(info: dict, max_h: int = 1080) -> str:
    """从同一份 yt-dlp formats 里挑一路低分辨率检测流直链（不额外发解析请求）。

    板端显示端是原始码流透传（不占解码），检测单独解一路 1080p H.264 比在板端
    解码 4K60 VP9 省得多：解码、帧下载、缩放开销都大幅下降。优先 H.264（硬解最省）、
    分辨率尽量高（不超过 max_h）、同分辨率下优先 ≤30fps。
    """
    best: tuple | None = None
    for f in info.get("formats") or []:
        u = str(f.get("url") or "")
        if not u:
            continue
        if str(f.get("protocol") or "") not in ("https", "http"):
            continue  # 跳过 m3u8 清单，只要直链
        if f.get("acodec") not in (None, "none"):
            continue  # 只要纯视频流（DASH video-only）
        h = int(f.get("height") or 0)
        if h <= 0 or h > max_h:
            continue
        vc = str(f.get("vcodec") or "")
        if not vc.startswith(("avc1", "vp9")):
            continue
        try:
            fps = float(f.get("fps") or 30.0)
        except Exception:
            fps = 30.0
        # 分辨率优先保证检测精度；同分辨率下优先 VP9：YouTube 的 H.264 带 B 帧
        # （重排要多等约 2 帧 ≈33ms），VP9 无 B 帧，原生 MPP 硬解可近乎逐包出帧
        key = (
            -h,
            0 if vc.startswith("vp9") else 1,
            0 if 0 < fps <= 31 else 1,
            abs(fps - 30.0),
        )
        if best is None or key < best[0]:
            best = (key, u, f.get("format_id"), h, vc, fps)
    if not best:
        return ""
    log.info("检测流已选定: format=%s %sp %s %.0ffps", best[2], best[3], best[4], best[5])
    return best[1]


def resolve_stream_ex(url: str, quality: str = "auto",
                      detect_quality: str = "1080p",
                      prefer_av1: bool = False) -> tuple[str, str, str, str]:
    """返回 (主直链, 标题, WebCodecs codec 串, 低分辨率检测直链)。

    同一份 yt-dlp 解析结果同时给出两路：主直链给浏览器显示（原始码流透传），
    检测直链给板端解码做目标检测。解析不到检测流时第四项为空串（回退单流）。
    prefer_av1=True 时高分辨率主直链优先 AV1（浏览器可硬解）。
    """
    info, direct, title, vcodec = _extract_info(url, quality, prefer_av1=prefer_av1)
    det_url = ""
    try:
        if info:
            det_url = pick_detect_url(info, quality_height(detect_quality))
    except Exception as exc:
        log.warning("挑选检测流失败（回退主码流解码）: %s", exc)
    return direct, title, vcodec, det_url
