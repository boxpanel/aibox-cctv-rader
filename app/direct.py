# -*- coding: utf-8 -*-
"""RTSP 直通：用 MediaMTX 把摄像头原流转给浏览器（WebRTC/WHEP），零转码。

MediaMTX 只做协议分发，不解码不编码：
- 由它拉摄像头（只占摄像头 1 路连接）
- 检测管线从 rtsp://127.0.0.1:8554/cam 拉同一路流，画面与浏览器完全同源
- 浏览器从 http://127.0.0.1:8889/cam/whep 直接看原画，服务端只推检测坐标
"""
from __future__ import annotations

import logging
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

TOOL_DIR = Path(__file__).resolve().parent.parent / "tools" / "mediamtx"
EXE = TOOL_DIR / "mediamtx.exe"
CONF = TOOL_DIR / "mediamtx_cctv.yml"
LOG_FILE = TOOL_DIR / "mediamtx.log"

RTSP_PORT = 8554
WEBRTC_PORT = 8889
WEBRTC_UDP_PORT = 8189
PATH_NAME = "cam"


@dataclass
class DirectInfo:
    mode: str          # pull | push
    rtsp_url: str
    whep_url: str


def available() -> bool:
    return EXE.exists()


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


class DirectServer:
    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.upstream = ""

    def start(self, camera_url: str) -> DirectInfo:
        """camera_url 为空则进入推流模式（等待外部把流推进来）。"""
        with self._lock:
            upstream = camera_url.strip()
            # 同一个上游且进程还活着就复用，避免重启打断正在看的播放/推流
            if (self._proc is not None and self._proc.poll() is None
                    and self.upstream == upstream and _port_open(WEBRTC_PORT)):
                mode = "pull" if upstream else "push"
                return DirectInfo(mode=mode, rtsp_url=self.rtsp_url, whep_url=self.whep_url)
            self._kill_stale()
            self.upstream = upstream
            self._write_config(upstream)
            self._launch()
            self._wait_ready()
        mode = "pull" if upstream else "push"
        return DirectInfo(mode=mode, rtsp_url=self.rtsp_url, whep_url=self.whep_url)

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True)
            else:
                self._kill_stale()

    # ---------- 地址 ----------
    @property
    def rtsp_url(self) -> str:
        return f"rtsp://127.0.0.1:{RTSP_PORT}/{PATH_NAME}"

    @property
    def whep_url(self) -> str:
        return f"http://127.0.0.1:{WEBRTC_PORT}/{PATH_NAME}/whep"

    # ---------- 内部 ----------
    @staticmethod
    def _kill_stale() -> None:
        """结束上次残留的 mediamtx，避免端口被占。"""
        if _port_open(WEBRTC_PORT) or _port_open(RTSP_PORT):
            subprocess.run(["taskkill", "/F", "/IM", "mediamtx.exe"], capture_output=True)
            time.sleep(0.4)

    def _write_config(self, upstream: str) -> None:
        if upstream:
            path_lines = (
                f'    source: "{upstream}"\n'
                "    sourceOnDemand: true\n"
                "    sourceOnDemandStartTimeout: 20s\n"
                "    rtspTransport: tcp\n"
            )
        else:
            # publisher 模式不能用 sourceOnDemand
            path_lines = "    source: publisher\n"

        CONF.write_text(
            "logLevel: info\n"
            "rtsp: true\n"
            f"rtspAddress: :{RTSP_PORT}\n"
            "rtspTransports: [tcp]\n"
            "webrtc: true\n"
            f"webrtcAddress: :{WEBRTC_PORT}\n"
            f"webrtcLocalUDPAddress: :{WEBRTC_UDP_PORT}\n"
            'webrtcAllowOrigins: ["*"]\n'
            "paths:\n"
            f"  {PATH_NAME}:\n"
            f"{path_lines}",
            encoding="utf-8",
        )

    def _launch(self) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = LOG_FILE.open("wb")
        self._proc = subprocess.Popen(
            [str(EXE), str(CONF)],
            cwd=str(TOOL_DIR),
            stdout=out,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )

    def _wait_ready(self, timeout: float = 8.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                detail = ""
                if LOG_FILE.exists():
                    detail = LOG_FILE.read_text(encoding="utf-8", errors="ignore")[-400:]
                raise RuntimeError(f"MediaMTX 启动失败（端口可能被占用）\n{detail}")
            if _port_open(WEBRTC_PORT):
                time.sleep(0.2)
                return
            time.sleep(0.1)
        raise RuntimeError("MediaMTX 启动超时")
