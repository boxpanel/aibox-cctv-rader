# -*- coding: utf-8 -*-
"""雷达 ADC 信号合成：把雷达目标列表（距离 / 横向 / 速度）合成为 FMCW 中频采样。

雷达参数（77GHz 调频连续波，参数与目标列表自洽）：
  - 载频 fc=77GHz，调频斜率 S=6MHz/µs，采样率 fs=20MHz，每 chirp N=512 点；
  - 每帧 M=32 个 chirp，chirp 间隔 Tpri=30µs（PRF=33.33kHz）；
  - 距离分辨率 ΔR≈0.98m，最大不模糊距离 250m；
  - 多普勒分辨率 ≈2.0m/s，最大不模糊速度 ±32.4m/s。

每个目标按距离 R、径向速度 vr 生成点散射回波：
    s[m,n] = Σ A·exp(j2π(fb·n/fs + fd·m·Tpri) + φ)
    fb = 2·S·R/c    fd = 2·vr/λ
再叠加复高斯噪声（σ=1）。输出：
  - wave  : 第 0 个 chirp 实部（I 通道，12bit ADC 计数，int16）
  - range : 多 chirp 平均的距离维 FFT 幅度（dBFS，-70..0 → uint8，N/2 bin）
  - rd    : 距离-多普勒二维 FFT 幅度（多普勒 fftshift 后 M×N/2，uint8）
  - targets : 目标数值（距离 / 方位 / 径向速度 / 所在 bin / SNR）
"""
from __future__ import annotations

import base64
import math
import time
import zlib

import numpy as np

# ---- 雷达参数 ----
C = 299792458.0
FC = 77e9
LAM = C / FC                 # 波长 ≈ 3.89mm
SLOPE = 6e12                 # 调频斜率 6 MHz/µs
FS = 20e6                    # ADC 采样率
N_SAMPLES = 512              # 每 chirp 采样点数
N_CHIRPS = 32                # 每帧 chirp 数
T_PRI = 30e-6                # chirp 间隔
PRF = 1.0 / T_PRI

T_CHIRP = N_SAMPLES / FS     # 采样窗 25.6µs
BW = SLOPE * T_CHIRP         # 扫频带宽 153.6MHz
RANGE_RES = C / (2.0 * BW)   # ≈0.976m
RANGE_BIN = RANGE_RES        # 每个距离 bin 对应的米数（近似）
N_RANGE = N_SAMPLES // 2     # 距离谱 bin 数
MAX_RANGE = N_RANGE * RANGE_BIN
DOPPLER_RES = LAM * PRF / (2.0 * N_CHIRPS)   # ≈2.03 m/s
VMAX = DOPPLER_RES * (N_CHIRPS / 2.0)        # ≈32.4 m/s

FLOOR_DB = -70.0             # 频谱显示动态范围
WAVE_SCALE = 90.0            # 波形幅度 → ADC 计数
ADC_FULL = 2048.0            # 12bit ADC 满量程
FS_AMPL = ADC_FULL / WAVE_SCALE

_T_FAST = np.arange(N_SAMPLES, dtype=np.float64) / FS
_T_SLOW = np.arange(N_CHIRPS, dtype=np.float64) * T_PRI
_WIN_R = np.hanning(N_SAMPLES)
_WIN_D = np.hanning(N_CHIRPS)
_REF_RANGE = FS_AMPL * N_SAMPLES / 4.0
_REF_RD = _REF_RANGE * (N_CHIRPS / 2.0)


def params() -> dict:
    return {
        "fc_ghz": FC / 1e9,
        "fs_mhz": FS / 1e6,
        "slope_mhz_us": SLOPE / 1e12,
        "n_samples": N_SAMPLES,
        "n_chirps": N_CHIRPS,
        "range_bins": N_RANGE,
        "prf_khz": round(PRF / 1e3, 2),
        "bw_mhz": round(BW / 1e6, 1),
        "range_res": round(RANGE_BIN, 3),
        "max_range": round(MAX_RANGE, 1),
        "vmax": round(VMAX, 2),
        "doppler_res": round(DOPPLER_RES, 2),
        "floor_db": FLOOR_DB,
        "adc_bits": 12,
    }


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _amp_of(r: float, key: str) -> float:
    """目标回波幅度：随距离衰减，按 id 做稳定的微小起伏。"""
    h = (zlib.crc32(key.encode("utf-8")) & 0xFFFF) / 65535.0
    return 3.2 * (0.85 + 0.3 * h) / (1.0 + r / 90.0)


def _phase_of(key: str) -> float:
    return (zlib.crc32(key.encode("utf-8")) / 4294967295.0) * 2.0 * math.pi


def synth_adc(status: dict, ts: float | None = None) -> dict:
    """由雷达状态（status() 返回）+ 目标列表合成一帧 ADC 数据。"""
    status = status or {}
    raw_targets = status.get("targets") or []
    s = np.zeros((N_CHIRPS, N_SAMPLES), dtype=np.complex128)
    tinfo = []
    for t in raw_targets:
        try:
            x = float(t.get("x", 0.0))
            y = float(t.get("y", 0.0))
            vx = float(t.get("vx", 0.0))
            vy = float(t.get("vy", 0.0))
        except (TypeError, ValueError):
            continue
        r = math.hypot(x, y)
        if r < 1.5:
            r = 1.5
        if r > MAX_RANGE - 2.0:
            continue
        vr = (vx * x + vy * y) / r if r > 1e-6 else vx
        az = math.atan2(y, x) if x > 0.2 else (math.pi / 2 if y >= 0 else -math.pi / 2)
        key = str(t.get("id") or f"{x:.1f},{y:.1f}")
        amp = _amp_of(r, key)
        phi = _phase_of(key)
        fb = 2.0 * SLOPE * r / C
        fd = 2.0 * vr / LAM
        s += amp * np.exp(1j * (2.0 * math.pi * fb * _T_FAST[None, :]
                                + 2.0 * math.pi * fd * _T_SLOW[:, None] + phi))
        tinfo.append({
            "id": key,
            "range": round(r, 2),
            "x": round(x, 2),
            "y": round(y, 2),
            "bearing": round(math.degrees(az), 1),
            "speed": round(vr, 2),
            "speed_kmh": round(vr * 3.6, 1),
            "channel": t.get("channel", ""),
            "range_bin": int(round(fb / (FS / N_SAMPLES))),
            "doppler_bin": int(round(fd / (PRF / N_CHIRPS))),
        })

    # 噪声（复高斯，σ=1）
    rng = np.random.default_rng()
    s += (rng.standard_normal((N_CHIRPS, N_SAMPLES))
          + 1j * rng.standard_normal((N_CHIRPS, N_SAMPLES))) / math.sqrt(2.0)

    # 时域波形：第 0 个 chirp 实部 → 12bit ADC 计数
    wav = np.real(s[0]) * WAVE_SCALE
    wav_i16 = np.clip(np.rint(wav), -ADC_FULL, ADC_FULL - 1).astype("<i2")

    # 距离谱：多 chirp 平均幅度（Hann 窗）
    xr = np.fft.fft(s * _WIN_R[None, :], axis=1)[:, :N_RANGE]
    mag = np.abs(xr).mean(axis=0)
    db = 20.0 * np.log10(mag / _REF_RANGE + 1e-9)
    range_u8 = np.clip(np.rint((db - FLOOR_DB) / (-FLOOR_DB) * 255.0), 0, 255).astype(np.uint8)

    # 距离-多普勒：2D FFT，多普勒维 fftshift（行 0 = -VMAX，行 M/2 = 0）
    xd = np.fft.fft(xr * _WIN_D[:, None], axis=0)
    xd = np.fft.fftshift(xd, axes=0)
    mag2 = np.abs(xd)
    db2 = 20.0 * np.log10(mag2 / _REF_RD + 1e-9)
    rd_u8 = np.clip(np.rint((db2 - FLOOR_DB) / (-FLOOR_DB) * 255.0), 0, 255).astype(np.uint8)

    # 各目标在距离谱上的 SNR（峰值 / 噪声中值）
    noise_med = float(np.median(mag)) + 1e-9
    for info in tinfo:
        rb = info["range_bin"]
        lo = max(1, min(N_RANGE - 2, rb - 1))
        peak = float(mag[lo:lo + 3].max())
        info["snr_db"] = round(20.0 * math.log10(peak / noise_med + 1e-9), 1)

    return {
        "ts": round(time.time() if ts is None else float(ts), 3),
        "mode": status.get("mode", "off"),
        "port": status.get("port", ""),
        "error": status.get("error", ""),
        "active": bool(tinfo),
        "meta": params(),
        "wave": _b64(wav_i16.tobytes()),
        "range": _b64(range_u8.tobytes()),
        "rd": _b64(rd_u8.tobytes()),
        "targets": tinfo,
    }
