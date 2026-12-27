# -*- coding: utf-8 -*-
"""音频与数据准备工具。"""
from __future__ import annotations

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.fft import dct, idct
import os


def load_audio(path: str, fs: int = 44100) -> np.ndarray:
    """读取音频 -> 单声道 float64，重采样到 fs，峰值归一化到 0.9。"""
    y, sr = sf.read(path, dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != fs:
        g = np.gcd(int(sr), fs)
        y = signal.resample_poly(y, fs // g, sr // g)
    peak = np.max(np.abs(y)) + 1e-12
    return y / peak * 0.9


def fit_length(x: np.ndarray, n: int, mode: str = "tile") -> np.ndarray:
    """把音频调整到至少 n 个样点：循环拼接（tile）或截断。"""
    if x.size >= n:
        return x[:n].copy()
    reps = int(np.ceil(n / x.size))
    y = np.tile(x, reps)[:n].copy()
    # 拼接处做 10ms 交叉淡化，避免爆音
    fade = int(0.01 * 44100)
    if fade > 1 and x.size > fade:
        for k in range(1, reps):
            s = k * x.size
            if s + fade <= y.size:
                y[s:s + fade] *= np.linspace(0, 1, fade)
    return y


def save_audio(path: str, x: np.ndarray, fs: int = 44100, subtype: str = "PCM_16"):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    x = np.clip(x, -1.0, 1.0)
    sf.write(path, x, fs, subtype=subtype)


def text_watermark(text: str = "JKY", size=(64, 43)) -> np.ndarray:
    """生成二值水印图（论文 Fig.3(a): 43x64 的 "JKY"），返回 shape=(h, w) 的 0/1 数组。"""
    from PIL import Image, ImageDraw, ImageFont
    w, h = size  # (宽, 高)
    img = Image.new("1", (w, h), 1)
    d = ImageDraw.Draw(img)
    font_paths = [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\consolab.ttf",
                  r"C:\Windows\Fonts\msyhbd.ttc"]
    base = next((p for p in font_paths if os.path.exists(p)), None)
    # 自动缩放到画布内（43px 宽的画布放 "JKY" 需要比按高度估算更小的字号）
    chosen, size = None, 6
    for s in range(int(h * 0.7), 5, -1):
        f = ImageFont.truetype(base, s) if base else ImageFont.load_default()
        bb = d.textbbox((0, 0), text, font=f)
        if (bb[2] - bb[0]) <= w * 0.92 and (bb[3] - bb[1]) <= h * 0.92:
            chosen, size = f, s
            break
    font = chosen or (ImageFont.truetype(base, 12) if base else ImageFont.load_default())
    bbox = d.textbbox((0, 0), text, font=font)
    d.text(((w - (bbox[2] - bbox[0])) / 2 - bbox[0],
            (h - (bbox[3] - bbox[1])) / 2 - bbox[1]), text, font=font, fill=0)
    arr = np.array(img, dtype=np.uint8)
    return (arr == 0).astype(np.uint8)   # 1 = 黑 = 水印比特 1


def random_bits(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, n, dtype=np.uint8)


def bits_to_image(bits: np.ndarray, shape) -> np.ndarray:
    return np.asarray(bits).reshape(shape)
