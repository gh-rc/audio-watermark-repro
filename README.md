# 自适应盲音频水印系统（论文复现）

复现论文：**Adaptive and blind audio watermarking algorithm based on dither modulation and butterfly optimization algorithm**
Qiuling Wu, Dandan Huang, Jiangchun Wei, Wenhui Chen. *Mathematical Biosciences and Engineering*, 2023, 20(6): 11482–11501. DOI: 10.3934/mbe.2023509

> 课程：语音识别与合成 · 大作业（内容保护方向）· 纯音频实验，不含 TFG 验证
>
> 本仓库不含训练权重，演示音频与全部实验结果均可由脚本自动生成，克隆后即可完整运行

---

## 1. 项目结构

```
audio_wm/            核心算法库
  core.py            DCT 域卷积/能量特征 + 抖动调制(DM) 的嵌入与盲提取（公式 2-13）
  attacks.py         论文 4.2 节的 10 类攻击 A-J
  metrics.py         SNR(17) / BER(18) / NC(21) / SSIM / LSD / 分段 SNR
  boa.py             蝴蝶优化算法 BOA（公式 14-20）与适应度函数
  utils.py           音频读写、重采样、水印图生成
experiments/
  tune.py            参数网格搜索（建立基线）
  reproduce.py       复现 Table 1/2/3，输出 CSV 与图
  run_boa.py         BOA 参数优化，产出 results/boa_best_*.json
app.py               Streamlit 前端（嵌入 / 盲提取 / 攻击测试 / BOA 优化）
data/                测试音频
results/             实验输出（表、图、BOA 收敛曲线）
docs/                华为云部署手册（含 deploy_evidence 运行截图）
report/              项目报告
```

## 2. 快速开始

```bash
# 1) 环境（Python 3.10+）
pip install -r requirements.txt

# 2) 跑一遍完整实验（约 5-10 分钟）
python experiments/reproduce.py            # 加 --quick 可缩短音频

# 3) 单独跑 BOA 参数优化（约 3-5 分钟）
python experiments/run_boa.py

# 4) 启动前端
streamlit run app.py
# 浏览器打开 http://localhost:8501
```

服务器上运行：

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.enableCORS false
```

## 3. 方法对应关系（与论文公式逐条对齐）

| 论文 | 实现 | 说明 |
|---|---|---|
| (2)(3) DCT-II | `core.embed/extract` 中 `scipy.fft.dct(type=2, norm='ortho')` | 正交 DCT-II |
| (6) 特征 CF | `core.feature` | 低频子带与中频子带的关系量 |
| (7) 量化 | `cfq = round(cf/delta)` | |
| (8) 双极性 | `w = +1 / -1` | |
| (9) 抖动调制 | `cf_new = delta*cfq + delta*w/4` | |
| (11) 比例 | `rho = f(cf_new/cf)` | 只缩放中频子带 |
| (12)(13) 盲提取 | `cf_q = delta*round(cf'/delta)`，`cf_q <= cf' → 1` | 不需要原音频 |
| (14)-(20) BOA | `audio_wm/boa.py` | 4 参数种群、香味、局部/全局搜索 |
| (22) 容量 | `core.capacity_bps` | Cap = L1·L2 / T |

**容量自洽**：论文给 N1=4096、43×64 水印、64 s 音频，但 4096×(43×64) = 11.3 M 样点 ≈ 256 s，
与 64 s 音频矛盾。改用 **N1=1024 / 512** 后，43×64 与 86×64 恰好落在 64 s 上
（1024×2752 = 2.82 M ≈ 64 s；512×5504 同理），与论文报告的 43 bps / 86 bps 一致。
论文原 r1=600@N1=4096 约 3.2 kHz，本实现按频率对齐缩放为 r1=150@1024。

## 4. 复现结果（本机实测）

见 

- 无攻击：BER ≈ 0.2%，SNR 35–40 dB（论文 0.00% / 27 dB，透明性优于论文）
- 重采样、低通、幅度缩放：BER ≈ 0.2%；MP3 128 kbps：BER 5.6%–6.2%
- 噪声 30 dB、8 bit 重量化：BER 20%–31%（论文 0.00%，明显偏差）
- 抖动 1/1000、TSM 1%、回声 50 ms：BER ≈ 50%（帧同步被破坏）

**偏差根因**（报告中详述）：
1. 论文 (6) 的互相关特征在语音帧上接近 0，`rho = CF'/CF` 条件数极差；本文改用对数域能量比特征后稳定。
2. BER 与帧能量强相关：高能量帧在噪声/重量化下 BER 0%–3%，静音帧 40%–50%（`results/ber_by_energy.json`）。
   论文语料为音乐（几乎无静音），故表观指标更好。
3. 论文未给出同步机制细节，固定帧网格在抖动/裁剪/TSM 下必然失同步。

## 5. 演示路径（约 3 分钟）

1. 打开 ① 嵌入水印，保持「使用内置示例音频」勾选（64 s 语音，无需上传），点「开始嵌入」
   → 页面显示 SNR ≈ 39 dB、BER ≈ 0.2%，并给出波形/语谱图与可下载的 WAV
2. 切到 ② 盲提取，选「使用①中嵌入的音频」，点「开始提取」→ 直接还原 JKY 水印图（不读原音频）
3. 切到 ③ 攻击测试，点「运行攻击测试」→ 10 类攻击的 BER/NC/SSIM 表 + 提取图 + 柱状图 + 可下载 CSV
4. 切到 ④ BOA 参数优化，点「开始优化」（约 30 s）→ 得到 r0=12, r1=25, N2=10, δ≈0.2486，
   SNR 29.96 dB、加权 BER 27.55%，并画出收敛曲线
   （29.96 dB 是 16 s 优化子集上的评估值；同一组参数在完整 64 s 音频上重跑为 30.99 dB，见表 1）
5. ⑤ 算法说明：方法流程与公式对应关系

前端默认参数（帧长 1024/512、δ=0.25、特征模式 log、BOA 的 M=10/MaxG=12/16 s 子集/种子 7）
与报告表 1—表 4 的实验配置完全一致，现场跑出来的数字与 `results/table1`—`table3` 一致。

> **数值口径**：抖动调制在量化边界附近对浮点实现细节敏感，换 numpy/scipy 版本或换机器重跑，
> SNR 可能出现 ±0.5 dB 级别的浮动，BER 结论（0.2% 量级）不变。表中数值为本项目定稿运行时的一次实测结果。

## 6. 前端功能（对应评分项）

| 评分项 | 页面 |
|---|---|
| 接入系统前端（10） | ① 嵌入水印（内置示例或上传→参数→下载 WAV） |
| 核心功能输入输出（45） | ② 盲提取（无需原音频，输出水印图） |
| 案例可视化与结果分析（10） | ③ 攻击测试（10 类攻击 BER/NC/SSIM + 提取图 + CSV） |
| 论文核心方法（25） | ④ BOA 参数优化（适应度=多攻击加权 BER 倒数） |
| 说明 | ⑤ 算法说明 |

## 7. 部署

见 `docs/华为云部署.md`（ECS + systemd + Nginx，单机即可运行）。云端实际运行的界面截图存放在 `docs/deploy_evidence/`，用于佐证「部署到华为云并实现功能」一项。

## 8. 已知局限

- 未实现论文 [27] 的频谱分布同步机制，抖动/裁剪攻击下失同步
- ODG 用 LSD/分段 SNR 近似（PEAQ/ITU-R BS.1387 需授权）
- 语料使用公开语音替代 TIMIT（TIMIT 需 LDC 授权）
- BOA 在 16 s 音频上优化后迁移参数，未做全量 64 s × 全部攻击的联合优化（算力约束）

## 9. 大文件说明

本项目不包含训练权重，也不依赖任何外部网盘文件：

- 演示音频 `results/demo_43bps_carried.wav`、`results/demo_86bps_carried.wav`（各 5.4 MB）由 `python experiments/reproduce.py` 自动生成，约 5 分钟；
- 一键部署包（代码 + 数据 + 结果）可由仓库内容自行打包，非运行所必需。

因此克隆仓库后即可完整复现，无需下载额外素材。

## 10. 结果与图表索引

| 文件 | 内容 |
|---|---|
| `results/table1_capacity_transparency.csv` | 透明性与容量（六种配置） |
| `results/table2_robustness.csv` | 十类攻击的 BER / NC / SSIM |
| `results/table3_complexity.csv` | 嵌入与提取耗时 |
| `results/boa_convergence.json` | BOA 收敛过程与最优解 |
| `results/boa_best_2752.json`、`boa_best_5504.json` | 两组最优参数 |
| `results/ber_by_energy.json` | 帧能量四分位下的 BER |
| `results/fig_*.png` | 波形、语谱、水印对比、BOA 收敛、能量-BER |
| `results/watermark_43x64.png`、`watermark_86x64.png` | 水印原图 |
| `report/自适应盲音频水印复现报告.docx` | 课程报告全文 |
| `docs/华为云部署.md`、`docs/deploy_evidence/` | 云端部署步骤与运行截图 |
