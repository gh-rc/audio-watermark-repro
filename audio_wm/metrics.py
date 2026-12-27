# -*- coding: utf-8 -*-
"""评价指标：SNR(17)、BER(18)、NC(21)、SSIM 以及 ODG 替代指标。"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def snr_db(x: np.ndarray, y: np.ndarray) -> float:
    """公式 (17): SNR = 10log10( sum x^2 / sum (x-x')^2 )"""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    noise = np.sum((y - x) ** 2)
    if noise <= 0:
        return 99.0
    return float(10 * np.log10(np.sum(x ** 2) / noise))


def ber(w_in: np.ndarray, w_out: np.ndarray) -> float:
    """公式 (18): 比特错误率，单位 %"""
    a = np.asarray(w_in).ravel()
    b = np.asarray(w_out).ravel()
    n = min(a.size, b.size)
    if n == 0:
        return 100.0
    return float(np.mean(a[:n] != b[:n]) * 100)


def nc(w_in: np.ndarray, w_out: np.ndarray) -> float:
    """公式 (21): 归一化相关"""
    a = np.asarray(w_in, np.float64).ravel()
    b = np.asarray(w_out, np.float64).ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    den = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)) + 1e-12
    return float(np.sum(a * b) / den)


def ssim(w_in: np.ndarray, w_out: np.ndarray, win: int = 7) -> float:
    """二值水印图的 SSIM（结构相似性），用于复现 Fig.6/Fig.7 的指标。"""
    a = np.asarray(w_in, np.float64)
    b = np.asarray(w_out, np.float64)
    if a.shape != b.shape:
        b = b.reshape(a.shape) if b.size == a.size else np.resize(b, a.shape)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_a = uniform_filter(a, win)
    mu_b = uniform_filter(b, win)
    sa = uniform_filter(a * a, win) - mu_a ** 2
    sb = uniform_filter(b * b, win) - mu_b ** 2
    sab = uniform_filter(a * b, win) - mu_a * mu_b
    num = (2 * mu_a * mu_b + C1) * (2 * sab + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2)
    return float(np.mean(num / den))


def log_spectral_distance(x: np.ndarray, y: np.ndarray, nfft: int = 1024) -> float:
    """对数谱距离 LSD(dB)：论文未给 ODG 计算细节，用 LSD 作为客观音质替代指标之一。"""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    win = np.hanning(nfft)
    hop = nfft // 2
    frames = max(1, (n - nfft) // hop)
    acc = []
    for i in range(frames):
        s = i * hop
        X = np.abs(np.fft.rfft(x[s:s + nfft] * win)) + 1e-8
        Y = np.abs(np.fft.rfft(y[s:s + nfft] * win)) + 1e-8
        acc.append(np.sqrt(np.mean((20 * np.log10(X) - 20 * np.log10(Y)) ** 2)))
    return float(np.mean(acc))


def segmental_snr(x: np.ndarray, y: np.ndarray, nfft: int = 512) -> float:
    """分段 SNR(dB)，比全局 SNR 更贴近主观感受。"""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    vals = []
    for s in range(0, n - nfft, nfft):
        xs, ys = x[s:s + nfft], y[s:s + nfft]
        ps = np.sum(xs ** 2)
        pn = np.sum((ys - xs) ** 2)
        if ps > 1e-6:
            vals.append(10 * np.log10(ps / (pn + 1e-12)))
    return float(np.median(vals)) if vals else 99.0


def odg_estimate(seg_snr: float) -> float:
    """ODG 粗估（PEAQ 的公共近似映射），仅作趋势参考，不能替代 PEAQ/ODG 标准值。

    映射来源：ITU-R BS.1387 的典型分段 SNR-ODG 经验关系，用于报告中的量级对照。
    """
    if seg_snr >= 40:
        return 0.0
    odg = -0.35 * (40 - seg_snr) / 4.0
    return float(np.clip(odg, -4.0, 0.0))
