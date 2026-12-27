# -*- coding: utf-8 -*-
"""目标函数 + 蝴蝶优化算法 (BOA)，对应论文第 3 节公式 (14)-(20)。

适应度:  Fit = 1 / I,  I = sum_j a_j * BER_j          (16)
约束:    SNR > SNR0 且 Cap > Cap0                      (16) 下方边界条件
位置:    B_i = (r0, r1, N2, delta)                     (14)
香味:    f = c * I^alpha                               (15)
局部:    B(t+1) = B(t) + (r^2 * B_i0 - B_i1) * f       (19)
全局:    B(t+1) = B(t) + (r^2 * g* - B(t)) * f         (20)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import core, metrics, attacks as atk


BOUNDS = {
    "r0": (1, 32),
    "r1": (24, 400),
    "n2": (2, 12),
    "delta": (0.02, 1.5),
}
NUM_ATTACKS_DEFAULT = ["A", "B", "D", "E", "F", "G", "I"]


class Fitness:
    """给定音频与水印，评估一组参数 (r0, r1, N2, delta) 的综合表现。"""

    def __init__(self, x, bits, fs=44100, attack_keys=None, snr0=20.0, cap0=20.0,
                 weights=None, frame_len=1024, cache=True):
        self.x = np.asarray(x, np.float64)
        self.bits = np.asarray(bits).ravel().astype(np.uint8)
        self.fs = fs
        self.attack_keys = attack_keys or NUM_ATTACKS_DEFAULT
        self.snr0 = snr0
        self.cap0 = cap0
        self.frame_len = frame_len
        self.duration = len(self.x) / fs
        self.cap = core.capacity_bps(self.bits.size, self.duration)
        self.weights = weights or {k: 1.0 / len(self.attack_keys) for k in self.attack_keys}
        self._cache = {}
        self.use_cache = cache
        self.n_eval = 0

    def _key(self, vec):
        r0, r1, n2, delta = vec
        return (int(r0), int(r1), int(n2), round(float(delta), 4))

    def params(self, vec) -> core.Params:
        r0, r1, n2, delta = vec
        # 保证 r1 与 r0 子带不重叠
        r1 = max(int(r1), int(r0) + int(n2) + 2)
        return core.Params(r0=int(r0), r1=int(r1), n2=int(n2),
                           delta=float(delta), frame_len=self.frame_len)

    def __call__(self, vec) -> dict:
        k = self._key(vec)
        if self.use_cache and k in self._cache:
            return self._cache[k]
        self.n_eval += 1

        p = self.params(vec)
        try:
            y = core.embed(self.x, self.bits, p, frame_len=self.frame_len)
        except Exception as e:                       # 参数非法
            res = {"ok": False, "fit": 1e-9, "why": str(e), "params": p.to_dict()}
            self._cache[k] = res
            return res

        snr = metrics.snr_db(self.x, y)
        if snr < self.snr0:                          # 透明性约束不满足
            res = {"ok": False, "fit": 1e-9, "snr": snr, "why": f"SNR {snr:.1f} < {self.snr0}",
                   "params": p.to_dict()}
            self._cache[k] = res
            return res

        bers, ncs = {}, {}
        for key in self.attack_keys:
            fn = next(f for kk, _, f in atk.ATTACKS if kk == key)
            y2 = fn(y, self.fs)
            b = core.extract(y2, self.bits.size, p, frame_len=self.frame_len)
            bers[key] = metrics.ber(self.bits, b)
            ncs[key] = metrics.nc(self.bits, b)

        I = sum(self.weights[k] * bers[k] for k in self.attack_keys) + 1e-6
        fit = 1.0 / I
        res = {
            "ok": True, "fit": float(fit), "I": float(I), "snr": float(snr),
            "ber": bers, "nc": ncs, "params": p.to_dict(),
            "cap": self.cap,
        }
        self._cache[k] = res
        return res


@dataclass
class BOAConfig:
    m: int = 10            # 种群规模 M
    c: float = 0.1         # 感知形态
    alpha: float = 0.1     # 幂指数
    p_switch: float = 0.8  # 切换概率 p
    max_gen: int = 20      # 最大迭代 MaxG
    seed: int = 42
    patience: int = 5      # 连续 N 代最优不变即停止（论文 Step8）
    log: list = field(default_factory=list)


def _clip(vec):
    """归一化空间 [0,1]^4 内裁剪。"""
    return np.clip(np.asarray(vec, dtype=float), 0.0, 1.0)


def _to_params(u):
    """归一化坐标 -> 物理参数 (r0, r1, N2, delta)。"""
    names = ["r0", "r1", "n2", "delta"]
    out = []
    for name, v in zip(names, u):
        lo, hi = BOUNDS[name]
        out.append(lo + float(np.clip(v, 0, 1)) * (hi - lo))
    return np.array(out, dtype=float)


def _to_unit(vec):
    names = ["r0", "r1", "n2", "delta"]
    return np.array([(float(v) - BOUNDS[n][0]) / (BOUNDS[n][1] - BOUNDS[n][0])
                     for n, v in zip(names, vec)], dtype=float)


def boa_optimize(fitness: Fitness, cfg: BOAConfig | None = None, init_vec=None) -> dict:
    """返回 dict(best_vec, best, history)。history 可直接画收敛曲线。

    实现说明：论文公式 (19)(20) 中的步长项与解的尺度强相关，而本题 4 个参数量纲
    差异巨大（r1 上千、delta 小于 1），直接套用时 f≈0.07 的步长经整数舍入后几乎
    不动。这里把搜索空间统一映射到 [0,1]^4 再套用同一组公式，公式形式不变、
    步长与量纲解耦。
    """
    cfg = cfg or BOAConfig()
    rng = np.random.default_rng(cfg.seed)

    pop = rng.uniform(0, 1, (cfg.m, 4))
    if init_vec is not None:
        pop[0] = _to_unit(init_vec)

    def evaluate(u):
        return fitness(_to_params(u))

    evals = [evaluate(u) for u in pop]
    fits = np.array([e["fit"] for e in evals])
    best_idx = int(np.argmax(fits))
    g_best, g_eval = pop[best_idx].copy(), evals[best_idx]
    history = [{"gen": 0, "best_fit": float(fits.max()),
                "mean_fit": float(fits.mean()), "best": g_eval["params"],
                "snr": g_eval.get("snr"), "I": g_eval.get("I")}]
    stale = 0

    for t in range(1, cfg.max_gen + 1):
        # 公式 (15): 香味强度 f = c * I^alpha（I 用归一化后的适应度，避免量纲爆炸）
        f = cfg.c * np.power(np.maximum(fits / max(fits.max(), 1e-12), 1e-6), cfg.alpha)
        f = np.clip(f, 0.02, 0.6)
        for i in range(cfg.m):
            if rng.random() <= cfg.p_switch:
                i0, i1 = rng.integers(0, cfg.m, 2)                      # (19) 局部搜索
                step = (rng.random() ** 2 * pop[i0] - pop[i1]) * f[i]
            else:
                step = (rng.random() ** 2 * g_best - pop[i]) * f[i]     # (20) 全局搜索
            pop[i] = _clip(pop[i] + step)
            evals[i] = evaluate(pop[i])
            fits[i] = evals[i]["fit"]

        idx = int(np.argmax(fits))
        if fits[idx] > history[-1]["best_fit"] + 1e-9:
            g_best, g_eval = pop[idx].copy(), evals[idx]
            stale = 0
        else:
            stale += 1
        history.append({"gen": t, "best_fit": float(max(fits.max(), history[-1]["best_fit"])),
                        "mean_fit": float(fits.mean()), "best": g_eval["params"],
                        "snr": g_eval.get("snr"), "I": g_eval.get("I")})
        if stale >= cfg.patience:
            break

    return {"best_vec": _to_params(g_best).tolist(), "best": g_eval, "history": history,
            "n_eval": fitness.n_eval, "generations": len(history) - 1}
