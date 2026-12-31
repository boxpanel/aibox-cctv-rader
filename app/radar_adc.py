# -*- coding: utf-8 -*-
"""雷达频域 IQ 幅值快照：把雷达目标列表直接映射为距离-多普勒复数谱并缓存。

雷达参数（77GHz 调频连续波，参数与目标列表自洽）：
  - 载频 fc=77GHz，调频斜率 S=6MHz/µs，采样率 fs=20MHz，每 chirp N=512 点；
  - 每帧 M=32 个 chirp，chirp 间隔 Tpri=30µs（PRF=33.33kHz）；
  - 距离分辨率 ΔR≈0.98m，最大不模糊距离 250m；
  - 多普勒分辨率 ≈2.0m/s，最大不模糊速度 ±32.4m/s。

不再合成假噪声、也不在请求时做 32×512 2D FFT：直接按目标距离/多普勒所在 bin
把频域复数 IQ 幅值写入稀疏谱（rd_iq），缓存结果并在目标快照变化时重建。由它
直接导出：
  - wave  : 第 0 个 chirp 的目标回波实部（I 通道，12bit ADC 计数，int16，无噪声）
  - range : 距离谱幅值（由 rd_iq 幅度累加得到，dBFS，-70..0 → uint8，N/2 bin）
  - rd    : 距离-多普勒二维复数 IQ 幅值（多普勒 fftshift 后 M×N/2，uint8）
  - targets : 目标数值（距离 / 方位 / 径向速度 / 所在 bin / SNR）
"""
from __future__ import annotations

import base64
import math
import threading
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
# 距离/多普勒 Hann 窗相干增益：FFT 单边峰值 ≈ 幅度 * N/4；多普勒维求和 ≈ * M/2
_REF_RANGE = FS_AMPL * N_SAMPLES / 4.0
_REF_RD = _REF_RANGE * (N_CHIRPS / 2.0)

_CACHE_LOCK = threading.Lock()
_CACHE: dict = {"key": None, "payload": None}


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


def _status_key(status: dict) -> tuple:
    """按稳定的雷达状态/目标快照生成缓存键（忽略 age/ts 等每帧变化字段）。"""
    raw_targets = status.get("targets") or []
    items = []
    for t in raw_targets:
        try:
            items.append((
                str(t.get("id") or ""),
                round(float(t.get("x", 0.0)), 2),
                round(float(t.get("y", 0.0)), 2),
                round(float(t.get("vx", 0.0)), 2),
                round(float(t.get("vy", 0.0)), 2),
                str(t.get("channel", "")),
            ))
        except (TypeError, ValueError):
            continue
    return (
        str(status.get("mode", "off")),
        str(status.get("port", "")),
        str(status.get("error", "")),
        tuple(items),
    )


def _to_u8(db: np.ndarray) -> np.ndarray:
    return np.clip(np.rint((db - FLOOR_DB) / (-FLOOR_DB) * 255.0), 0, 255).astype(np.uint8)


def _build(status: dict) -> dict:
    """直接从目标生成距离-多普勒频域复数 IQ 幅值谱（无噪声、无 FFT）。"""
    raw_targets = status.get("targets") or []
    rd_iq = np.zeros((N_CHIRPS, N_RANGE), dtype=np.complex64)
    wave_sig = np.zeros(N_SAMPLES, dtype=np.float64)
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
        range_bin = int(round(fb / (FS / N_SAMPLES)))
        doppler_bin = int(round(fd / (PRF / N_CHIRPS)))
        if 0 <= range_bin < N_RANGE:
            # 多普勒维 fftshift 后：行 0 = -VMAX，行 M/2 = 0
            row = (doppler_bin + N_CHIRPS // 2) % N_CHIRPS
            range_amp = amp * (N_SAMPLES / 4.0)
            rd_amp = range_amp * (N_CHIRPS / 2.0)
            rd_iq[row, range_bin] += np.complex64(rd_amp * complex(math.cos(phi), math.sin(phi)))
        # 第 0 个 chirp 的目标回波实部（不再叠加假噪声）
        wave_sig += amp * np.cos(2.0 * math.pi * fb * _T_FAST + phi)
        tinfo.append({
            "id": key,
            "range": round(r, 2),
            "x": round(x, 2),
            "y": round(y, 2),
            "bearing": round(math.degrees(az), 1),
            "speed": round(vr, 2),
            "speed_kmh": round(vr * 3.6, 1),
            "channel": t.get("channel", ""),
            "range_bin": range_bin,
            "doppler_bin": doppler_bin,
        })

    wav_i16 = np.clip(np.rint(wave_sig * WAVE_SCALE), -ADC_FULL, ADC_FULL - 1).astype("<i2")

    # 距离谱：由距离-多普勒复数谱的幅度按列求和 / (M/2)，等价于多 chirp 平均后的距离 FFT 幅度
    rd_mag = np.abs(rd_iq)
    range_mag = rd_mag.sum(axis=0) / (N_CHIRPS / 2.0)
    range_db = 20.0 * np.log10(range_mag / _REF_RANGE + 1e-9)
    range_u8 = _to_u8(range_db)

    rd_db = 20.0 * np.log10(rd_mag / _REF_RD + 1e-9)
    rd_u8 = _to_u8(rd_db)

    # SNR：目标所在距离 bin 的峰值相对显示底噪（-70dBFS）
    for info in tinfo:
        rb = info["range_bin"]
        if 0 <= rb < N_RANGE:
            info["snr_db"] = round(max(0.0, float(range_db[rb]) - FLOOR_DB), 1)
        else:
            info["snr_db"] = 0.0

    return {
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


def snapshot_adc(status: dict, ts: float | None = None) -> dict:
    """返回缓存的频域复数 IQ 幅值快照；目标快照不变时零计算直接复用。"""
    status = status or {}
    key = _status_key(status)
    now_ts = round(time.time() if ts is None else float(ts), 3)
    with _CACHE_LOCK:
        cached = _CACHE.get("payload")
        if cached is not None and _CACHE.get("key") == key:
            out = dict(cached)
            out["ts"] = now_ts
            return out
    payload = _build(status)
    with _CACHE_LOCK:
        _CACHE["key"] = key
        _CACHE["payload"] = payload
    out = dict(payload)
    out["ts"] = now_ts
    return out
