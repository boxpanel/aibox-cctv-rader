# -*- coding: utf-8 -*-
"""客户端软件版本：APP_VERSION + git 短提交号（取自仓库 HEAD，打包无 .git 时省略）。

用于页面、启动日志与云端设备上报，区分不同安装批次的软件版本；
硬件适配差异（RKNN 产物、输入分辨率、运行时参数）由云端「机型+平台」设备模板承载，
体现在 device_plan.adapt_info() 的硬件适配版本里。
"""
from __future__ import annotations

import functools
import subprocess
from pathlib import Path

APP_VERSION = "1.0.0"

ROOT = Path(__file__).resolve().parent.parent


@functools.lru_cache(maxsize=1)
def git_sha() -> str:
    """当前仓库 HEAD 的短提交号（失败返回空串）。"""
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return ""


@functools.lru_cache(maxsize=1)
def version_string() -> str:
    """完整软件版本，如 1.0.0+2479da0。"""
    sha = git_sha()
    return f"{APP_VERSION}+{sha}" if sha else APP_VERSION
