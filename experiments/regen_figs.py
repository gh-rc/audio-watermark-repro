# -*- coding: utf-8 -*-
"""只重生成水印图与对比图（不跑全部攻击，几秒完成）。

用法: python experiments/regen_figs.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio_wm import core, utils  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FS = 44100


def params_for(nbits, hop):
    path = os.path.join(RES, f"boa_best_{nbits}.json")
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))["params"]
        d["r1"] = max(int(d["r1"]), int(d["r0"]) + int(d["n2"]) + 2)
        return core.Params(**{k: v for k, v in d.items()
                              if k in core.Params.__dataclass_fields__})
    return core.Params(r0=2, r1=int(40 * hop / 1024), n2=8, delta=0.25,
                       frame_len=hop, mode="log")


def main():
    x0 = utils.load_audio(os.path.join(ROOT, "data", "jfk.wav"), FS)
    rows = []
    for w, hop in [(43, 1024), (86, 512)]:
        nbits = w * 64
        x = utils.fit_length(x0, nbits * hop)
        bits = utils.text_watermark("JKY", (w, 64)).ravel()
        p = params_for(nbits, hop)
        y = core.embed(x, bits, p)
        b = core.extract(y, nbits, p)
        rows.append((w, bits, b, p))

        # 保存该组的音频与单独水印图，方便前端/报告使用
        utils.save_audio(os.path.join(ROOT, "results", f"demo_{w}bps_carried.wav"), y, FS)
        from PIL import Image
        im = Image.fromarray(((1 - bits.reshape(64, w)) * 255).astype(np.uint8))
        im.resize((w * 6, 64 * 6), Image.NEAREST).save(
            os.path.join(ROOT, "results", f"watermark_{w}x64.png"))

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.4), dpi=140)
    for i, (w, bits, b, p) in enumerate(rows):
        axes[0, i].imshow((1 - bits.reshape(64, w)) * 255, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(f"原始水印 {w}×64", fontsize=8)
        axes[0, i].axis("off")
        axes[1, i].imshow((1 - b.reshape(64, w)) * 255, cmap="gray", vmin=0, vmax=255)
        axes[1, i].set_title(f"提取结果（{nbits_ber(bits, b):.2f}% BER）", fontsize=8)
        axes[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_watermarks.png"))
    print("已重生成 results/fig_watermarks.png")


def nbits_ber(a, b):
    return 100 * float(np.mean(np.asarray(a).ravel() != np.asarray(b).ravel()))


if __name__ == "__main__":
    main()
