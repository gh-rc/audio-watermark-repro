# -*- coding: utf-8 -*-
"""复现论文 Table 1 / Table 2 / Table 3，并输出图表与 CSV。

用法:
    python experiments/reproduce.py            # 完整实验（约 5-10 分钟）
    python experiments/reproduce.py --quick    # 快速版（30 秒音频，不跑 BOA）

产物:
    results/table1_capacity_transparency.csv
    results/table2_robustness.csv
    results/table3_complexity.csv
    results/summary.md
    results/fig_waveform.png  fig_spectrogram.png  fig_watermarks.png
    results/fig_ber_energy.png  (BER 与帧能量关系，复现偏差分析用)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio_wm import core, metrics, utils, attacks as atk  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

GROUPS = [
    # (名称, 水印宽, 水印高, 帧长)
    ("第一组 43×64", 43, 64, 1024),
    ("第二组 86×64", 86, 64, 512),
]


def prepare(quick=False):
    src = os.path.join(ROOT, "data", "jfk.wav")
    fs = 44100
    total = 64 if not quick else 24
    x = utils.load_audio(src, fs)
    x = utils.fit_length(x, int(total * fs))
    return x, fs


def build_params(frame_len, dur, nbits, kind):
    """三种配置：论文原式 / 本文稳定实现 / BOA 优化结果（若存在）。

    论文原始设定为 N1=4096、r0=20、r1=600。本实现为满足容量自洽（见报告 3.1）
    改用 N1=1024/512，因此按"频率对齐"缩放谱线索引：k_new = k_paper * N1/4096，
    保证子带落在同一物理频段（r1=600@4096 ≈ 3.2 kHz）。
    """
    scale = frame_len / 4096.0
    if kind == "paper":
        return core.Params(r0=max(int(round(20 * scale)), 1),
                           r1=max(int(round(600 * scale)), 8),
                           n2=5, delta=0.4, frame_len=frame_len, mode="cross")
    if kind == "fixed":
        return core.Params(r0=2, r1=int(40 * frame_len / 1024), n2=8,
                           delta=0.25, frame_len=frame_len, mode="log")
    boa_path = os.path.join(RES, f"boa_best_{nbits}.json")
    if os.path.exists(boa_path):
        with open(boa_path, encoding="utf-8") as f:
            d = json.load(f)["params"]
        d["r1"] = max(int(d["r1"]), int(d["r0"]) + int(d["n2"]) + 2)   # 防止子带重叠
        return core.Params(**{k: v for k, v in d.items()
                              if k in core.Params.__dataclass_fields__})
    return build_params(frame_len, dur, nbits, "fixed")


def eval_config(x, bits, p, fs, embedded=None):
    nbits = bits.size
    if embedded is None:
        t0 = time.time()
        embedded = core.embed(x, bits, p)
        t_emb = time.time() - t0
    else:
        t_emb = np.nan

    t0 = time.time()
    b = core.extract(embedded, nbits, p)
    t_ext = time.time() - t0

    shape = (64, bits.size // 64)
    row = {
        "SNR": metrics.snr_db(x, embedded),
        "LSD": metrics.log_spectral_distance(x, embedded),
        "BER0": metrics.ber(bits, b),
        "NC": metrics.nc(bits, b),
        "SSIM": metrics.ssim(bits.reshape(shape), b.reshape(shape)),
        "Cap": nbits / (len(x) / fs),
        "t_embed": t_emb,
        "t_extract": t_ext,
    }
    per_attack = {}
    for k, name, fn in atk.ATTACKS:
        y2 = fn(embedded, fs)
        if y2.size < p.frame_len * nbits:            # 裁剪类攻击：补零后提取
            y2 = np.pad(y2, (0, p.frame_len * nbits - y2.size))
        b2 = core.extract(y2, nbits, p)
        per_attack[k] = {
            "name": name,
            "BER": metrics.ber(bits, b2),
            "NC": metrics.nc(bits, b2),
            "SSIM": metrics.ssim(bits.reshape(shape), b2.reshape(shape)),
        }
    return row, per_attack, embedded, b


def save_figs(x, y1, y2, bits1, bits2, b1, b2, w1=43, w2=86):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    # 波形与语谱图
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), dpi=130)
    for ax, (sig, title) in zip(axes, [(x, "(a) 原始音频"), (y1, "(b) 携带水印（43bps）"),
                                       (y2, "(c) 携带水印（86bps）")]):
        t = np.arange(min(len(sig), 5 * 44100)) / 44100
        ax.plot(t, sig[:t.size], lw=0.3)
        ax.set_xlim(0, 5)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅度")
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_waveform.png"))
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), dpi=130)
    for ax, (sig, title) in zip(axes, [(x, "(a) 原始"), (y1, "(b) 43bps"), (y2, "(c) 86bps")]):
        f, t, S = signal.spectrogram(np.asarray(sig[:5 * 44100], np.float64), 44100,
                                     nperseg=1024, noverlap=768)
        ax.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", cmap="turbo")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("频率 / kHz")
    axes[-1].set_xlabel("时间 / s")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_spectrogram.png"))
    plt.close(fig)

    # 提取出的水印图
    def to_img(b, w):
        return (1 - np.asarray(b).reshape(64, w).astype(np.uint8)) * 255
    imgs = [to_img(bits1, w1), to_img(b1, w1), to_img(bits2, w2), to_img(b2, w2)]
    titles = ["(a) 原始 43×64", "(b) 提取 43bps", "(c) 原始 86×64", "(d) 提取 86bps"]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.4), dpi=130)
    for ax, im, title in zip(axes, imgs, titles):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_watermarks.png"))
    plt.close(fig)


def ber_vs_energy(x, bits, p, fs, keys=("A", "E")):
    """按帧能量分位统计 BER —— 用于说明"静音帧主导误差"。"""
    hop = p.frame_len
    nbits = bits.size
    y = core.embed(x, bits, p)
    E = np.array([np.sum(x[i * hop:(i + 1) * hop] ** 2) for i in range(nbits)])
    out = {}
    for k in keys:
        y2 = atk.ATTACK_MAP[k](y, fs)
        b = core.extract(y2, nbits, p)
        err = (b != bits).astype(float)
        rows = []
        for lo, hi in [(0, 25), (25, 50), (50, 75), (75, 100)]:
            m = (E >= np.percentile(E, lo)) & (E <= np.percentile(E, hi))
            rows.append((lo, hi, int(m.sum()), float(100 * err[m].mean())))
        out[k] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    fs = 44100
    x, fs = prepare(args.quick)
    print(f"测试音频：{len(x)/fs:.1f}s @ {fs}Hz")

    table1, table2, table3 = [], [], []
    embedded_cache = {}

    for gname, w, h, hop in GROUPS:
        nbits = w * h
        need = nbits * hop
        xx = utils.fit_length(x, need)
        bits = utils.text_watermark("JKY", (w, h)).ravel()
        if bits.size != nbits:
            bits = utils.random_bits(nbits, seed=3)
        print(f"\n=== {gname} | 帧长 {hop} | 比特 {nbits} | "
              f"容量 {nbits/(len(xx)/fs):.1f} bps | 音频 {len(xx)/fs:.1f}s ===")

        for kind, label in [("paper", "论文原式(cross)"), ("fixed", "本文实现(log)"), ("boa", "BOA优化")]:
            p = build_params(hop, len(xx) / fs, nbits, kind)
            try:
                row, per, y, b = eval_config(xx, bits, p, fs)
            except Exception as e:
                print(f"  [跳过] {label}: {e}")
                continue
            table1.append({
                "组": gname, "配置": label,
                "SNR(dB)": round(row["SNR"], 2),
                "LSD(dB)": round(row["LSD"], 2),
                "BER(%)": round(row["BER0"], 2),
                "NC": round(row["NC"], 4),
                "SSIM": round(row["SSIM"], 4),
                "Cap(bps)": round(row["Cap"], 1),
            })
            table3.append({
                "组": gname, "配置": label,
                "嵌入耗时(s)": None if np.isnan(row["t_embed"]) else round(row["t_embed"], 2),
                "提取耗时(s)": round(row["t_extract"], 2),
            })
            for k, d in per.items():
                table2.append({"组": gname, "配置": label, "攻击": k, "名称": d["name"],
                               "BER(%)": round(d["BER"], 2), "NC": round(d["NC"], 4),
                               "SSIM": round(d["SSIM"], 4)})
            embedded_cache[(gname, label)] = (y, b, p)
            print(f"  {label:16s} SNR={row['SNR']:6.2f}dB BER={row['BER0']:6.2f}% "
                  f"NC={row['NC']:.3f} 攻击BER: " +
                  " ".join(f"{k}:{d['BER']:.1f}" for k, d in per.items()))

    # ---- 写 CSV ----
    def dump(name, rows, fields):
        path = os.path.join(RES, name)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            for r in rows:
                wr.writerow({k: r.get(k) for k in fields})
        print("写出", path)

    dump("table1_capacity_transparency.csv", table1,
         ["组", "配置", "SNR(dB)", "LSD(dB)", "BER(%)", "NC", "SSIM", "Cap(bps)"])
    dump("table2_robustness.csv", table2, ["组", "配置", "攻击", "名称", "BER(%)", "NC", "SSIM"])
    dump("table3_complexity.csv", table3, ["组", "配置", "嵌入耗时(s)", "提取耗时(s)"])

    # ---- 图 ----
    try:
        key1 = ("第一组 43×64", "本文实现(log)")
        key2 = ("第二组 86×64", "本文实现(log)")
        if key1 in embedded_cache and key2 in embedded_cache:
            y1, b1, p1 = embedded_cache[key1]
            y2, b2, p2 = embedded_cache[key2]
            bits1 = utils.text_watermark("JKY", (43, 64)).ravel()
            bits2 = utils.text_watermark("JKY", (86, 64)).ravel()
            save_figs(x[:len(y1)], y1, y2, bits1, bits2, b1, b2, 43, 86)
            print("图表已生成")
    except Exception as e:
        print("绘图失败:", e)

    # ---- BER-能量分析 ----
    try:
        p = build_params(1024, len(x), 43 * 64, "fixed")
        xx = utils.fit_length(x, 43 * 64 * 1024)
        bits = utils.text_watermark("JKY", (43, 64)).ravel()
        prof = ber_vs_energy(xx, bits, p, fs)
        with open(os.path.join(RES, "ber_by_energy.json"), "w", encoding="utf-8") as f:
            json.dump(prof, f, ensure_ascii=False, indent=1)
        print("BER-能量分析:", prof)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        labels = ["0-25%", "25-50%", "50-75%", "75-100%"]
        fig, ax = plt.subplots(figsize=(6, 3.2), dpi=140)
        w = 0.35
        xpos = np.arange(4)
        for j, (k, name, color) in enumerate([("A", "噪声 30dB", "#4c72b0"),
                                             ("E", "重量化 8bit", "#dd8452")]):
            if k in prof:
                ax.bar(xpos + (j - 0.5) * w, [r[3] for r in prof[k]], w,
                       label=name, color=color)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"帧能量 {l}" for l in labels])
        ax.set_ylabel("BER / %")
        ax.set_title("攻击后 BER 与帧能量的关系（同一音频、同一参数）", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "fig_ber_energy.png"))
        plt.close(fig)
        print("BER-能量图已生成")
    except Exception as e:
        print("BER-能量分析失败:", e)

    print("\n全部实验完成，结果见 results/")


if __name__ == "__main__":
    main()
