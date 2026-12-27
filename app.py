# -*- coding: utf-8 -*-
"""音频水印系统前端：上传音频 -> 嵌入/提取 -> 攻击测试 -> BOA 参数优化。

本地运行:  streamlit run app.py
云端运行:  streamlit run app.py --server.port 8501 --server.address 0.0.0.0
"""
from __future__ import annotations

import io
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import signal

from audio_wm import core, metrics, utils, attacks as atk
from audio_wm.boa import BOAConfig, Fitness, boa_optimize

# 中文字体（Linux 服务器上若无中文字体会自动回退，不影响功能）
for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]:
    try:
        matplotlib.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False

FS = 44100
st.set_page_config(page_title="自适应盲音频水印系统", layout="wide")

# ----------------------------- 会话状态 -----------------------------
def init_state():
    for k, v in {"carrier": None, "wm_bits": None, "wm_shape": (64, 43),
                 "carried": None, "params": core.Params()}.items():
        st.session_state.setdefault(k, v)


init_state()


def read_upload(f) -> np.ndarray:
    """上传文件 -> 44.1k 单声道 float（支持 wav/flac/mp3，mp3 依赖 libsndfile 版本）。"""
    data = f.read()
    y, sr = __import__("soundfile").read(io.BytesIO(data), dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != FS:
        g = np.gcd(int(sr), FS)
        y = signal.resample_poly(y, FS // g, sr // g)
    peak = np.max(np.abs(y)) + 1e-12
    return y / peak * 0.9


def wav_bytes(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    import soundfile as sf
    sf.write(buf, np.clip(x, -1, 1), FS, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def img_bytes(arr: np.ndarray, scale: int = 6) -> bytes:
    from PIL import Image
    im = Image.fromarray((1 - np.asarray(arr).astype(np.uint8)) * 255)
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def fig_wave(x: np.ndarray, y: np.ndarray = None, title="波形"):
    fig, ax = plt.subplots(figsize=(7, 2.2), dpi=110)
    t = np.arange(x.size) / FS
    ax.plot(t, x, lw=0.4, color="#4c72b0", label="原始")
    if y is not None:
        ax.plot(t[:y.size], y[:y.size], lw=0.4, color="#dd8452", alpha=0.8, label="携带水印")
        ax.legend(loc="upper right", fontsize=7)
    ax.set_xlabel("时间 / s", fontsize=8)
    ax.set_ylabel("幅度", fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def fig_spec(x: np.ndarray, y: np.ndarray = None, title="语谱图"):
    n = 2 if y is not None else 1
    fig, axes = plt.subplots(n, 1, figsize=(7, 2.1 * n), dpi=110, squeeze=False)
    for i, sig in enumerate([x, y][:n] if y is not None else [x]):
        f, t, S = signal.spectrogram(np.asarray(sig, np.float64), FS, nperseg=512, noverlap=384)
        axes[i, 0].pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", cmap="turbo")
        axes[i, 0].set_ylabel("频率/kHz", fontsize=8)
        axes[i, 0].set_title(["原始语谱图", "携带水印语谱图"][i] if n == 2 else title, fontsize=9)
    axes[-1, 0].set_xlabel("时间 / s", fontsize=8)
    fig.tight_layout()
    return fig


def params_from_ui(prefix: str, cap_bits: int, duration: float) -> core.Params:
    raw = duration * FS / max(cap_bits, 1)
    hop = int(2 ** round(np.log2(max(raw, 1))))
    hop = int(min(2048, max(256, hop)))          # 取 2 的幂，与报告实验一致
    c1, c2, c3, c4, c5 = st.columns(5)
    r0 = c1.number_input("r0 低频起点", 1, 200, 2, key=f"{prefix}_r0")
    r1 = c2.number_input("r1 中频起点", 8, 800, 40, key=f"{prefix}_r1")
    n2 = c3.number_input("N2 谱线数", 2, 40, 8, key=f"{prefix}_n2")
    delta = c4.number_input("δ 量化步长", 0.0001, 2.0, 0.25, step=0.001,
                            format="%.4f", key=f"{prefix}_d")
    mode = c5.selectbox("特征模式", ["log", "energy", "cross"], key=f"{prefix}_m",
                        help="log=对数域能量比(本文实现，推荐)；energy=线性能量比；cross=论文(6)原式")
    return core.Params(r0=int(r0), r1=int(r1), n2=int(n2), delta=float(delta),
                       frame_len=hop, mode=mode)


# ------------------------------- 界面 -------------------------------
st.title("自适应盲音频水印系统")
st.caption("复现论文：Adaptive and blind audio watermarking based on dither modulation "
           "and butterfly optimization algorithm (MBE 2023)")

tab_embed, tab_extract, tab_attack, tab_boa, tab_about = st.tabs(
    ["① 嵌入水印", "② 盲提取", "③ 攻击测试", "④ BOA 参数优化", "⑤ 算法说明"])

# ------------------------------ ① 嵌入 ------------------------------
with tab_embed:
    c1, c2 = st.columns([3, 2])
    with c1:
        use_demo = st.checkbox("使用内置示例音频（64 s 语音，免上传）", value=True)
        af = None
        if not use_demo:
            af = st.file_uploader("上传原始音频（wav / flac / mp3）",
                                  type=["wav", "flac", "mp3"], key="up_a")
        if use_demo:
            demo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "data", "jfk.wav")
            xd = utils.fit_length(utils.load_audio(demo_path, FS), 64 * FS)
            st.session_state["carrier"] = xd
            st.audio(wav_bytes(xd))
            st.caption(f"示例音频：{xd.size / FS:.0f} s，{FS} Hz，单声道")
        elif af:
            st.session_state["carrier"] = read_upload(af)
            st.audio(af)
    with c2:
        wf = st.file_uploader("上传二值水印图片（可选，默认 JKY）", type=["png", "bmp", "jpg"], key="up_w")
        cap = st.selectbox("水印规格（对应论文两组实验）",
                           ["43×64 (43 bps)", "86×64 (86 bps)"])
        shape = (64, 43) if cap.startswith("43") else (64, 86)

    if st.session_state["carrier"] is not None:
        x = st.session_state["carrier"]
        nbits = shape[0] * shape[1]
        need = nbits * max(256, int(len(x) // nbits))
        if x.size < need:
            st.warning(f"音频约 {x.size/FS:.1f}s，容量 {nbits/ (x.size/FS):.0f} bps；"
                       f"若要 43 bps 请上传 ≥ {nbits*1024/FS:.0f}s 音频，或降低水印规格。")

        if wf:
            from PIL import Image
            im = Image.open(io.BytesIO(wf.read())).convert("L").resize((shape[1], shape[0]))
            bits = (np.array(im) < 128).astype(np.uint8).ravel()
            st.image(im, caption="上传的水印（已二值化）", width=120)
        else:
            wm = utils.text_watermark("JKY", (shape[1], shape[0]))
            bits = wm.ravel()
            st.image(img_bytes(wm), caption="默认水印 JKY", width=120)

        st.session_state["wm_bits"] = bits
        st.session_state["wm_shape"] = shape

        with st.expander("算法参数（默认值来自参数搜索，可直接用）", expanded=False):
            p = params_from_ui("emb", nbits, len(x) / FS)
        st.session_state["params"] = p

        if st.button("开始嵌入", type="primary"):
            with st.spinner("嵌入中…"):
                t0 = time.time()
                y = core.embed(x, bits, p)
                dt = time.time() - t0
                b = core.extract(y, nbits, p)
            snr = metrics.snr_db(x, y)
            ber = metrics.ber(bits, b)
            st.success(f"嵌入完成：{dt:.2f}s，SNR = {snr:.2f} dB，无攻击 BER = {ber:.3f}%")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("SNR", f"{snr:.2f} dB")
            m2.metric("BER", f"{ber:.3f}%")
            m3.metric("容量", f"{nbits/(len(x)/FS):.0f} bps")
            m4.metric("帧长", f"{p.frame_len}")
            st.pyplot(fig_wave(x, y))
            st.pyplot(fig_spec(x, y))
            st.session_state["carried"] = y
            st.download_button("下载携带水印音频 (WAV)", wav_bytes(y),
                               file_name="carried.wav", mime="audio/wav")

# ------------------------------ ② 提取 ------------------------------
with tab_extract:
    st.write("盲提取只需携带水印的音频，不需要原始音频。")
    src2 = st.radio("提取对象", ["使用①中嵌入的音频", "上传携带水印音频"],
                    horizontal=True, key="src_extract")
    cf = None
    y_in = None
    if src2.startswith("使用"):
        y_in = st.session_state.get("carried")
        if y_in is None:
            st.info("请先在①中点击“开始嵌入”，或改为上传携带水印音频。")
    else:
        cf = st.file_uploader("上传携带水印音频", type=["wav", "flac", "mp3"], key="up_c")

    shape_in = st.selectbox("水印规格", ["43×64 (43 bps)", "86×64 (86 bps)"], key="ex_cap")
    ex_shape = (64, 43) if shape_in.startswith("43") else (64, 86)

    if st.button("开始提取", type="primary"):
        y = y_in if y_in is not None else (read_upload(cf) if cf else None)
        if y is None:
            st.warning("没有可用的携带水印音频。")
        else:
            nbits = ex_shape[0] * ex_shape[1]
            p = st.session_state["params"]
            if p.frame_len * nbits > y.size:
                st.error(f"音频长度不足：需要 {p.frame_len*nbits/FS:.1f}s，"
                         f"实际 {y.size/FS:.1f}s")
            else:
                b = core.extract(y, nbits, p)
                wm = b.reshape(ex_shape)
                st.image(img_bytes(wm), caption="提取出的水印", width=140)
                st.download_button("下载提取的水印图", img_bytes(wm),
                                   file_name="extracted.png", mime="image/png")
                ref = st.session_state.get("wm_bits")
                if ref is not None and ref.size == b.size:
                    st.metric("与原始水印 BER", f"{metrics.ber(ref, b):.3f}%")
                    st.metric("NC", f"{metrics.nc(ref, b):.4f}")
                    st.metric("SSIM", f"{metrics.ssim(ref.reshape(ex_shape), wm):.4f}")

# ---------------------------- ③ 攻击测试 ----------------------------
with tab_attack:
    st.write("对携带水印音频施加论文 4.2 节的 10 类攻击，统计 BER / NC / SSIM 并可视化。")
    src = st.radio("测试对象", ["使用①中嵌入的音频", "上传携带水印音频"],
                   horizontal=True, key="src_attack")
    y = None
    if src.startswith("使用") and st.session_state.get("carried") is not None:
        y = st.session_state["carried"]
    elif src == "上传携带水印音频":
        f2 = st.file_uploader("上传携带水印音频", type=["wav", "flac", "mp3"], key="up_atk")
        if f2:
            y = read_upload(f2)

    keys = st.multiselect("选择攻击类型（默认全选）", [f"{k} {n}" for k, n, _ in atk.ATTACKS],
                          default=[f"{k} {n}" for k, n, _ in atk.ATTACKS])
    sel = [s.split()[0] for s in keys]
    if y is not None and st.button("运行攻击测试", type="primary"):
        p = st.session_state["params"]
        bits = st.session_state["wm_bits"]
        shape = st.session_state["wm_shape"]
        rows = []
        cols = st.columns(5)
        for i, k in enumerate(sel):
            y2 = atk.ATTACK_MAP[k](y, FS)
            nbits = bits.size
            if y2.size < p.frame_len * nbits:
                y2 = np.pad(y2, (0, p.frame_len * nbits - y2.size))
            b = core.extract(y2, nbits, p)
            wm2 = b.reshape(shape)
            rows.append({"攻击": k, "名称": atk.ATTACK_NAME[k],
                         "BER(%)": round(metrics.ber(bits, b), 2),
                         "NC": round(metrics.nc(bits, b), 4),
                         "SSIM": round(metrics.ssim(bits.reshape(shape), wm2), 4)})
            if i < 5:
                cols[i].image(img_bytes(wm2), caption=f"{k} {atk.ATTACK_NAME[k]}", width=90)
        df = pd.DataFrame(rows).sort_values("BER(%)")
        st.dataframe(df, width="stretch")
        st.download_button("下载结果 CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="attack_results.csv", mime="text/csv")
        st.bar_chart(df.set_index("攻击")["BER(%)"])

# ---------------------------- ④ BOA 优化 ----------------------------
with tab_boa:
    st.write("论文第 3 节：以多攻击加权 BER 的倒数为适应度，用蝴蝶优化算法搜索 (r0, r1, N2, δ)。")
    if st.session_state["carrier"] is None:
        st.info("请先在①中上传原始音频。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        M = c1.number_input("种群规模 M", 4, 40, 10)
        G = c2.number_input("最大迭代 MaxG", 2, 100, 12)
        seconds = c3.number_input("优化用音频长度(s)", 5, 64, 16)
        att = c4.multiselect("参与优化的攻击", [f"{k} {n}" for k, n, _ in atk.ATTACKS],
                             default=["A 噪声 30dB", "B 回声 50ms", "D 低通 12kHz",
                                      "E 重量化 8bit", "I 抖动 1/1000"])
        if st.button("开始优化", type="primary"):
            x0 = st.session_state["carrier"]
            n = min(len(x0), int(seconds * FS))
            nbits = n // 1024
            f = Fitness(x0[:n], utils.random_bits(nbits, 11), FS,
                        attack_keys=[a.split()[0] for a in att], frame_len=1024)
            with st.spinner(f"优化中，约需 {M*G*0.6:.0f} 秒…"):
                res = boa_optimize(f, BOAConfig(m=int(M), max_gen=int(G),
                                                patience=4, seed=7),
                                   init_vec=[2, 40, 8, 0.25])
            st.success(f"最优参数: {res['best']['params']}；"
                       f"SNR={res['best'].get('snr', 0):.2f} dB；"
                       f"加权 BER={res['best'].get('I', 0):.3f}%")
            hist = pd.DataFrame(res["history"])
            st.line_chart(hist.set_index("gen")["best_fit"])
            st.dataframe(hist, width="stretch")
            bp = core.Params(**{k: v for k, v in res["best"]["params"].items()
                                if k in core.Params.__dataclass_fields__})
            st.session_state["params"] = bp

# ---------------------------- ⑤ 说明 ----------------------------
with tab_about:
    st.markdown("""
### 方法流程
1. 音频切帧（非重叠，N1 点/帧，1 bit/帧），帧数 × 帧长 = 音频长度
2. 每帧做 DCT-II（公式 2、3）
3. 取低频子带 X_l0(r0, N2) 与中频子带 X_im(r1, N2)
4. 计算特征 CF_im，量化得到 CFQ_im（公式 6、7）
5. 水印比特映射为 ±1（公式 8），构造 CF'_im = δ·CFQ + δ·w/4（公式 9）
6. 反解缩放比例 ρ，仅修改中频子带（公式 5、11）
7. IDCT 还原该帧，拼回音频
8. 提取：读帧 → DCT → 算特征 → 量化 → 比较 CF''_im 与 CF'_im（公式 12、13）

### 前端依赖项
- 上传 → 嵌入 → 下载：`①嵌入水印`
- 盲提取（无原音频）：`②盲提取`
- 案例可视化与结果分析：`③攻击测试`（BER/NC/SSIM + 提取图）
- 参数自适应：`④BOA 参数优化`
""")
