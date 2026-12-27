# -*- coding: utf-8 -*-
"""运行 BOA 参数优化，把最优参数写入 results/boa_best_<nbits>.json。

为控制耗时，优化在 16 s 音频（hop=1024）上进行，得到的 (r0, r1, N2, δ)
再按帧长比例迁移到完整 64 s 实验（r1 按 N1/1024 缩放）。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio_wm import core, utils, metrics  # noqa: E402
from audio_wm.boa import BOAConfig, Fitness, boa_optimize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


def main():
    fs = 44100
    hop = 1024
    seconds = 16
    x = utils.fit_length(utils.load_audio(os.path.join(ROOT, "data", "jfk.wav"), fs),
                         seconds * fs)
    nbits = len(x) // hop
    bits = utils.random_bits(nbits, seed=11)

    keys = ["A", "B", "D", "E", "I"]      # 覆盖噪声/回声/低通/重量化/抖动
    fit = Fitness(x, bits, fs, attack_keys=keys, snr0=20.0, frame_len=hop)
    print(f"优化音频 {seconds}s, {nbits} 比特, 攻击 {keys}")

    cfg = BOAConfig(m=10, max_gen=12, patience=4, seed=7)
    res = boa_optimize(fit, cfg, init_vec=[2, 40, 8, 0.25])
    print("最优:", json.dumps(res["best"]["params"], ensure_ascii=False))
    print(f"SNR={res['best'].get('snr'):.2f} dB, 加权BER={res['best'].get('I'):.2f}%, "
          f"评估次数={res['n_eval']}, 代数={res['generations']}")

    # 记录收敛曲线
    with open(os.path.join(RES, "boa_convergence.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    saved = {}
    for nbits_full, group_hop in [(43 * 64, 1024), (86 * 64, 512)]:
        p = res["best"]["params"]
        params = core.Params(r0=max(1, int(round(p["r0"] * group_hop / hop))),
                             r1=max(8, int(round(p["r1"] * group_hop / hop))),
                             n2=int(p["n2"]), delta=float(p["delta"]),
                             frame_len=group_hop, mode="log")
        path = os.path.join(RES, f"boa_best_{nbits_full}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"params": params.to_dict(), "source": "run_boa.py"}, f,
                      ensure_ascii=False, indent=1)
        saved[nbits_full] = params.to_dict()
        print("写出", path, params.to_dict())

    # 与固定参数对比（同一 16s 音频）
    p_fixed = core.Params(r0=2, r1=40, n2=8, delta=0.25, frame_len=hop, mode="log")
    p_boa = core.Params(**{k: v for k, v in saved[43 * 64].items()
                           if k in core.Params.__dataclass_fields__})
    for name, p in [("固定参数", p_fixed), ("BOA 优化", p_boa)]:
        y = core.embed(x, bits, p)
        b = core.extract(y, bits.size, p)
        print(f"{name}: SNR={metrics.snr_db(x, y):.2f}dB BER={metrics.ber(bits, b):.2f}% "
              f"参数={p.to_dict()}")


if __name__ == "__main__":
    main()
