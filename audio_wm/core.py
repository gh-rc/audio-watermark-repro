# -*- coding: utf-8 -*-
"""论文 core 算法复现：DCT 域卷积特征 + 抖动调制(DM) 的自适应盲音频水印。

对应论文:
  Wu Q., Huang D., Wei J., Chen W.
  "Adaptive and blind audio watermarking algorithm based on dither modulation
   and butterfly optimization algorithm", MBE, 20(6): 11482-11501, 2023.

实现对应关系（公式编号沿用论文）:
  (2)(3)  DCT-II 正交变换            -> scipy.fft.dct(norm='ortho')
  (4)     子带频率 f_k = k*fs/(2*N1) -> 仅用于报告与可视化，不参与运算
  (6)     特征 CF_im                 -> feature()
  (7)     量化 CFQ_im = round(CF/delta)
  (8)     二值 -> 双极性 w in {+1,-1}
  (9)     CF'_im = delta*CFQ + delta*w/4
  (10)(11) rho_m = CF'_im / CF_im   -> 用比例缩放中频子带
  (12)    提取端重建 CF''_im = delta*CFQ'
  (13)    判决: CF''_im <= CF'_im  => 1, 否则 0
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy.fft import dct, idct


@dataclass
class Params:
    """论文中的 4 个关键参数 (r0, r1, N2, delta)，外加帧长与特征模式。"""
    r0: int = 2          # 低频子带起始谱线位置
    r1: int = 40         # 中频子带起始谱线位置
    n2: int = 6          # 子带谱线数 N2
    delta: float = 0.2   # 量化步长 delta
    frame_len: int = 1024  # 每帧样点数 N1（1 bit / 帧）
    rho_min: float = 0.5   # 音质保护：缩放比例下限
    rho_max: float = 2.0   # 音质保护：缩放比例上限
    mode: str = "log"      # "log"=对数域能量比(推荐); "energy"=线性能量比; "cross"=论文(6)

    def to_dict(self):
        return asdict(self)

    def check(self):
        need = max(self.r0 + self.n2, self.r1 + self.n2)
        if need > self.frame_len:
            raise ValueError(f"子带越界: 需要 {need} <= frame_len {self.frame_len}")


def energy_select_frame(frames: np.ndarray) -> int:
    """论文 Step2 中"选择能量最高的浊音帧"的等价实现（用于分片选帧）。"""
    e = np.sum(frames ** 2, axis=1)
    return int(np.argmax(e))


def feature(X: np.ndarray, p: Params) -> float:
    """论文公式 (6) 的特征：中频子带相对于低频子带的变化量。

    mode="log"（默认工作实现，推荐）：在对数域量化能量比
        CF_log = ln( mean(|X_im|²) / mean(|X_l0|²) )
        对中频带缩放 rho 后 CF_log 平移 2·ln rho，故 rho = exp((CF'-CF)/2)。
        量化步长 δ 因此等价于"相对能量改变量"，跨帧自适应，条件数良好。

    mode="energy"：CF = mean(|X_im|²)/mean(|X_l0|²)，rho = sqrt(CF'/CF)。

    mode="cross"（论文原式）：CF = mean(|X_l0 ⊛ X_im|)/mean(|X_l0|²)。
        实测该量在语音帧上大量接近 0（低频带与中频带近似正交），rho 会爆炸，
        无攻击 BER 已随 delta 恶化，报告"复现偏差"一节给出实测数据。

    三种模式都满足 CF' = f(rho)，因此公式 (7)(9)(12)(13) 的量化/判决逻辑完全一致。
    """
    xl = X[p.r0:p.r0 + p.n2]
    xm = X[p.r1:p.r1 + p.n2]
    den = np.mean(np.abs(xl) ** 2) + 1e-12
    if p.mode == "log":
        ratio = (np.mean(np.abs(xm) ** 2) + 1e-12) / den
        return float(np.log(ratio))
    if p.mode == "energy":
        return float(np.mean(np.abs(xm) ** 2) / den)
    conv = np.convolve(xl, xm)
    return float(np.mean(np.abs(conv)) / den)


def rho_of(cf: float, cf_new: float, p: Params) -> float:
    """由特征变化反解中频子带缩放比例。"""
    if p.mode == "log":
        return float(np.exp(np.clip((cf_new - cf) / 2.0, -1.5, 1.5)))
    if cf <= 0:
        return 1.0
    if p.mode == "energy":
        return float(np.sqrt(max(cf_new, 1e-12) / cf))
    return float(cf_new / cf)


def embed(x: np.ndarray, bits: np.ndarray, p: Params,
          frame_len: int | None = None, clip_rho: bool = True) -> np.ndarray:
    """嵌入水印。bits: 一维 0/1 数组；返回携带水印的音频（等长）。"""
    p.check()
    x = np.asarray(x, dtype=np.float64)
    bits = np.asarray(bits).ravel().astype(np.uint8)
    hop = int(frame_len or p.frame_len)
    nbits = bits.size

    if hop * nbits > x.size:
        raise ValueError(f"音频太短: 需要 {(hop*nbits)/44100:.1f}s, 实际 {x.size/44100:.1f}s")

    out = x.copy()
    w = np.where(bits > 0, 1.0, -1.0)
    rhos = np.ones(nbits)
    skipped = 0

    for i in range(nbits):
        s, e = i * hop, (i + 1) * hop
        frame = x[s:e]
        X = dct(frame, type=2, norm="ortho")
        cf = feature(X, p)
        if abs(cf) < 1e-9:                 # 特征退化帧，跳过（记为 1 个可能错误位）
            skipped += 1
            continue
        cfq = np.round(cf / p.delta)       # (7)
        if p.mode != "log":
            cfq = max(cfq, 1.0)            # 非对数模式下特征恒正，量化下界保证 rho > 0
        cf_new = p.delta * cfq + p.delta * w[i] / 4.0   # (9)
        rho = rho_of(cf, cf_new, p)        # (11)
        if clip_rho:
            rho = float(np.clip(rho, p.rho_min, p.rho_max))
        X[p.r1:p.r1 + p.n2] *= rho          # (5) 仅缩放中频子带
        out[s:e] = idct(X, type=2, norm="ortho")
        rhos[i] = rho

    embed_last = {"skipped": skipped, "rho_mean": float(rhos.mean()),
                  "rho_std": float(rhos.std())}
    return out


def extract(x: np.ndarray, nbits: int, p: Params,
            frame_len: int | None = None) -> np.ndarray:
    """盲提取：不需要原始音频。返回 0/1 数组（长度 nbits）。"""
    p.check()
    x = np.asarray(x, dtype=np.float64)
    hop = int(frame_len or p.frame_len)
    if hop * nbits > x.size:
        raise ValueError("音频长度不足，无法提取指定比特数")

    bits = np.zeros(nbits, dtype=np.uint8)
    for i in range(nbits):
        X = dct(x[i * hop:(i + 1) * hop], type=2, norm="ortho")
        cf = feature(X, p)
        cfq = np.round(cf / p.delta)        # (7)
        cf_q = p.delta * cfq                # (12)
        bits[i] = 1 if cf_q <= cf else 0    # (13)
    return bits


def capacity_bps(nbits: int, duration_s: float) -> float:
    """公式 (22): Cap = L1*L2 / T"""
    return nbits / duration_s


def band_freqs(p: Params, fs: int = 44100) -> dict:
    """公式 (4): 子带对应的实际频率范围（用于报告说明）。"""
    f = lambda k: k * fs / (2 * p.frame_len)
    return {
        "low_band_hz": (f(p.r0), f(p.r0 + p.n2 - 1)),
        "mid_band_hz": (f(p.r1), f(p.r1 + p.n2 - 1)),
        "frame_ms": 1000 * p.frame_len / fs,
    }
