# -*- coding: utf-8 -*-
"""参数搜索：在"无攻击"条件下寻找 BER=0 且 SNR 最高的 (r0, r1, N2, delta)。

论文 Table 1 里 "No" 组用固定参数 (20, 600, 5, 0.4)，"Yes" 组用 BOA 搜索出的参数。
本脚本用于先建立可信的基线参数，再交给 BOA 在攻击条件下微调。
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from audio_wm import core, metrics, utils  # noqa: E402


def main():
    fs = 44100
    src = os.path.join(ROOT, "data", "jfk.wav")
    nbits = 43 * 64
    hop = 1024
    need = nbits * hop
    x = utils.fit_length(utils.load_audio(src, fs), need)
    bits = utils.text_watermark("JKY", (64, 43)).ravel()
    print(f"音频 {len(x)/fs:.2f}s, 比特 {nbits}, 单片帧长 {hop} ({1000*hop/fs:.1f}ms), "
          f"容量 {nbits/(len(x)/fs):.1f} bps")

    rows = []
    t0 = time.time()
    for r0, n2, r1 in itertools.product([2, 4, 8], [3, 5, 8], [40, 80, 120, 160, 200]):
        if r1 <= r0 + n2 + 1:
            continue
        for delta in [0.1, 0.2, 0.4]:
            p = core.Params(r0=r0, r1=r1, n2=n2, delta=delta, frame_len=hop)
            y = core.embed(x, bits, p)
            b = core.extract(y, nbits, p)
            rows.append({
                "r0": r0, "r1": r1, "n2": n2, "delta": delta,
                "snr": round(metrics.snr_db(x, y), 2),
                "ber": round(metrics.ber(bits, b), 3),
                "nc": round(metrics.nc(bits, b), 4),
            })
    dt = time.time() - t0
    ok = [r for r in rows if r["ber"] == 0.0]
    ok.sort(key=lambda r: -r["snr"])
    print(f"\n共 {len(rows)} 组配置，耗时 {dt:.1f}s，BER=0 的有 {len(ok)} 组")
    print("\n== BER=0 且 SNR 最高的 12 组 ==")
    for r in ok[:12]:
        print(r)
    bad = [r for r in rows if r["ber"] > 0]
    bad.sort(key=lambda r: r["ber"])
    print("\n== BER 最差的 5 组（说明特征退化现象）==")
    for r in bad[:5]:
        print(r)

    out = os.path.join(ROOT, "results", "tune_grid.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
