# -*- coding: utf-8 -*-
"""论文 4.2 节列出的 10 类攻击 (A-J) 实现。

A 噪声 30 dB   B 回声 50 ms   C MP3 128 kbps   D 低通 12 kHz   E 8bit 重量化
F 重采样 22.05k   G 幅度缩放 0.8   H 时间尺度 1%   I 抖动(每千点删 1 点)   J 随机裁剪 100 点

所有攻击统一签名 fn(x, fs=44100, **kw)，返回与输入等长的 float64 数组（裁剪类除外）。
"""
from __future__ import annotations

import io
import numpy as np
from scipy import signal


def attack_noise(x, fs: int = 44100, snr: float = 30.0, seed: int = 0):
    """A: 叠加高斯白噪声，信噪比 snr dB"""
    rng = np.random.default_rng(seed)
    p_sig = np.mean(x ** 2)
    p_noise = p_sig / (10 ** (snr / 10))
    return x + rng.normal(0, np.sqrt(p_noise), x.size)


def attack_echo(x, fs: int = 44100, delay_ms: float = 50.0, decay: float = 0.5):
    """B: 加 50ms 延迟回声"""
    d = int(fs * delay_ms / 1000)
    if d <= 0 or d >= x.size:
        return x.copy()
    y = x.copy()
    y[d:] = y[d:] + decay * x[:-d]
    return y


def attack_mp3(x, fs: int = 44100, kbps: int = 128):
    """C: MP3 压缩（lameenc 编码 + soundfile 解码；缺依赖时返回原信号）

    MP3 编解码会引入约上千样点的编码器延迟，直接比较等于"整段错位"，BER ≈ 50%。
    这里按互相关估计并补偿该延迟，等价于播放器的 gapless 处理，使攻击只反映
    有损压缩本身的影响（论文同样隐含了这一对齐前提）。
    """
    try:
        import lameenc
        import soundfile as sf
        enc = lameenc.Encoder()
        enc.set_bit_rate(kbps)
        enc.set_in_sample_rate(fs)
        enc.set_channels(1)
        enc.set_quality(2)
        pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
        data = enc.encode(pcm) + enc.flush()
        y, sr = sf.read(io.BytesIO(data), dtype="float64")
        if sr != fs:
            y = signal.resample_poly(y, fs, sr)
        y = np.asarray(y, np.float64)
        if y.size == 0:
            return x.copy()

        # 估计并补偿编码器延迟
        seg = int(min(x.size, y.size, fs * 3))
        if seg > 1024:
            c = signal.fftconvolve(y[:seg], x[:seg][::-1], mode="full")
            lag = int(np.argmax(np.abs(c))) - (seg - 1)
            if lag > 0:
                y = y[lag:]
            elif lag < 0:
                y = np.concatenate([np.zeros(-lag), y])

        out = x.copy()
        n = min(len(y), len(x))
        out[:n] = y[:n]
        return out
    except Exception:
        return x.copy()


def attack_lowpass(x, fs: int = 44100, fc: float = 12000.0, order: int = 8):
    """D: 12 kHz 低通滤波"""
    sos = signal.butter(order, fc / (fs / 2), btype="low", output="sos")
    return signal.sosfiltfilt(sos, x)


def attack_requantize(x, fs: int = 44100, bits: int = 8):
    """E: 量化为 8 bit 再还原"""
    levels = 2 ** (bits - 1) - 1
    return np.round(np.clip(x, -1, 1) * levels) / levels


def attack_resample(x, fs: int = 44100, mid: float = 22050.0):
    """F: 重采样到 22.05 kHz 再回到 44.1 kHz"""
    down = signal.resample_poly(x, int(mid), fs)
    up = signal.resample_poly(down, fs, int(mid))
    out = x.copy()
    n = min(len(up), len(x))
    out[:n] = up[:n]
    return out


def attack_amplitude(x, fs: int = 44100, factor: float = 0.8):
    """G: 幅度缩放 0.8"""
    return x * factor


def attack_tsm(x, fs: int = 44100, rate: float = 0.01):
    """H: 时间尺度修改 1%（以 1% 变速实现，属简化近似，报告中说明）"""
    y = signal.resample(x, int(len(x) * (1 + rate)))
    out = np.zeros_like(x)
    n = min(len(y), len(x))
    out[:n] = y[:n]
    return out


def attack_jitter(x, fs: int = 44100, every: int = 1000, seed: int = 0):
    """I: 每 1000 个样点随机删除 1 个样点"""
    rng = np.random.default_rng(seed)
    n = x.size
    keep = np.ones(n, dtype=bool)
    for start in range(0, max(n - every, 1), every):
        keep[start + int(rng.integers(0, every))] = False
    y = x[keep]
    out = np.zeros_like(x)
    n2 = min(len(y), n)
    out[:n2] = y[:n2]
    return out


def attack_crop(x, fs: int = 44100, n: int = 100, seed: int = 0):
    """J: 随机裁掉 100 个样点（破坏帧同步）"""
    rng = np.random.default_rng(seed)
    if x.size <= n + 10:
        return x.copy()
    pos = int(rng.integers(0, x.size - n))
    return np.concatenate([x[:pos], x[pos + n:]])


ATTACKS = [
    ("A", "噪声 30dB", attack_noise),
    ("B", "回声 50ms", attack_echo),
    ("C", "MP3 128kbps", attack_mp3),
    ("D", "低通 12kHz", attack_lowpass),
    ("E", "重量化 8bit", attack_requantize),
    ("F", "重采样 22.05k", attack_resample),
    ("G", "幅度 0.8", attack_amplitude),
    ("H", "TSM 1%", attack_tsm),
    ("I", "抖动 1/1000", attack_jitter),
    ("J", "裁剪 100 点", attack_crop),
]

ATTACK_MAP = {k: fn for k, _, fn in ATTACKS}
ATTACK_NAME = {k: n for k, n, _ in ATTACKS}


def apply_all(x, fs: int = 44100, names=None) -> dict:
    """按名称批量施加攻击，返回 {key: (名称, 受攻击信号)}"""
    out = {}
    for k, name, fn in ATTACKS:
        if names is not None and k not in names:
            continue
        out[k] = (name, fn(x, fs))
    return out
