# 复现报告: SoScale-2611.16426

- **论文:** [SoScale: Second-Order Scale Search for FP4 Quantization](https://arxiv.org/abs/2611.16426) (arXiv:2611.16426)
- **仓库:** (no official repo)
- **环境:** ROCm 7.1.25424 / torch 2.10.0+rocm7.1 / transformers 5.12.1 / lm_eval 0.4.11

| model | config | algorithm | metric | paper | 实测 | 判定 | 原因 |
|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | BF16 | - | avg_acc_strict | 74.31 | 74.34(+0.03) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | RTN | avg_acc_strict | 69.71 | 70.25(+0.54) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | GPTQ | avg_acc_strict | 70.89 | 70.36(-0.53) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | BlockRotation | avg_acc_strict | 69.71 | 69.87(+0.16) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | ScaleSearch | avg_acc_strict | 70.56 | 70.46(-0.1) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | SoScale | avg_acc_strict | 70.92 | 71.11(+0.19) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | SoScale w/ Had. | avg_acc_strict | 71.66 | 71.73(+0.07) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | RTN | avg_acc_strict | 72.62 | 72.88(+0.26) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | GPTQ | avg_acc_strict | 72.57 | 73.09(+0.52) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | BlockRotation | avg_acc_strict | 71.76 | 71.59(-0.17) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | ScaleSearch | avg_acc_strict | 72.81 | 73.35(+0.54) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | SoScale | avg_acc_strict | 73.56 | 73.38(-0.18) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | SoScale w/ Had. | avg_acc_strict | 73.08 | 73.04(-0.04) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | RTN | avg_acc_strict | 72.11 | 72.17(+0.06) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | GPTQ | avg_acc_strict | 72.89 | 72.85(-0.04) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | BlockRotation | avg_acc_strict | 72.15 | 72.48(+0.33) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | ScaleSearch | avg_acc_strict | 72.42 | 72.11(-0.31) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | SoScale | avg_acc_strict | 72.95 | 73.22(+0.27) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | SoScale w/ Had. | avg_acc_strict | 73.1 | 73.01(-0.09) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | ScaleSearch-w | avg_acc_strict | 70.03 | 69.57(-0.46) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | SoScale-w | avg_acc_strict | 70.54 | 70.52(-0.02) | MATCH | — |
| Qwen/Qwen3-8B | MXFP4 | SoScale-w w/ Had. | avg_acc_strict | 71.95 | 71.93(-0.02) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | ScaleSearch-w | avg_acc_strict | 72.78 | 72.83(+0.05) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | SoScale-w | avg_acc_strict | 72.79 | 73.28(+0.49) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | SoScale-w w/ Had. | avg_acc_strict | 72.86 | 73.37(+0.51) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | ScaleSearch-w | avg_acc_strict | 71.86 | 72.19(+0.33) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | SoScale-w | avg_acc_strict | 72.68 | 72.68(+0.00) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | SoScale-w w/ Had. | avg_acc_strict | 73.28 | 73.34(+0.06) | MATCH | — |
| Qwen/Qwen3-14B | BF16 | - | avg_acc_strict | 76.98 | 76.97(-0.01) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | RTN | avg_acc_strict | 73.79 | 73.82(+0.03) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | GPTQ | avg_acc_strict | 74.4 | 74.63(+0.23) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | BlockRotation | avg_acc_strict | 73.82 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | MXFP4 | ScaleSearch | avg_acc_strict | 74.16 | 74.01(-0.15) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | SoScale | avg_acc_strict | 74.79 | 74.69(-0.1) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | SoScale w/ Had. | avg_acc_strict | 74.8 | 74.77(-0.03) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | RTN | avg_acc_strict | 75.17 | 75.02(-0.15) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | GPTQ | avg_acc_strict | 75.6 | 75.21(-0.39) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | BlockRotation | avg_acc_strict | 74.8 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | NVFP4 | ScaleSearch | avg_acc_strict | 75.65 | 75.61(-0.04) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | SoScale | avg_acc_strict | 76.16 | 75.83(-0.33) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | SoScale w/ Had. | avg_acc_strict | 76.36 | 76.22(-0.14) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | RTN | avg_acc_strict | 75.93 | 75.96(+0.03) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | GPTQ | avg_acc_strict | 76.13 | 76.37(+0.24) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | BlockRotation | avg_acc_strict | 75.99 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | HiF4 | ScaleSearch | avg_acc_strict | 76.05 | 76.23(+0.18) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | SoScale | avg_acc_strict | 76.52 | 76.31(-0.21) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | SoScale w/ Had. | avg_acc_strict | 76.31 | 76.08(-0.23) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | ScaleSearch-w | avg_acc_strict | 73.65 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | MXFP4 | SoScale-w | avg_acc_strict | 74.72 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | MXFP4 | SoScale-w w/ Had. | avg_acc_strict | 74.92 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | NVFP4 | ScaleSearch-w | avg_acc_strict | 75.56 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | NVFP4 | SoScale-w | avg_acc_strict | 76.01 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | NVFP4 | SoScale-w w/ Had. | avg_acc_strict | 76.09 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | HiF4 | ScaleSearch-w | avg_acc_strict | 75.8 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | HiF4 | SoScale-w | avg_acc_strict | 76.17 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-14B | HiF4 | SoScale-w w/ Had. | avg_acc_strict | 76.62 | — | — | 论文参考值，未复现 |
| Qwen/Qwen3-8B | MXFP4 | MSE + recovery | avg_acc_strict | 70.61 | 70.72(+0.11) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | MSE + recovery | avg_acc_strict | 72.7 | 73.07(+0.37) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | MSE + recovery | avg_acc_strict | 72.63 | 72.76(+0.13) | MATCH | — |

## 结论
- 共 59 个 claim:MATCH 47 · PARTIAL 0 · FAIL 0 · BLOCKED 12。
- 12 个 BLOCKED 未产出可比数值(见各自 reason),非「未复现」。

## 差距分析
### 算法概览

![SoScale 算法概览](figures/soscale_overview.png)

SoScale 不改各格式的 FP4 payload 取整规则，只决定每个权重块用**哪个合法 scale code**。对每个 FP4 块 Q，
在默认 max-abs code 附近的小窗口里，用 Hessian 加权误差 `e^T H_QQ e`（而不是局部 MSE）给候选打分，
逐行选最优 code 并提交；再用 GPTQ 的回代 `W_F -= E_Q U_QQ^{-1} U_QF` 把块误差传播到尚未量化的列，
后续块的搜索就在已补偿的权重上进行。

### 复现范围

论文无官方代码，`impl/` 是完全从零的 PyTorch 实现（`formats.py` = MXFP4/NVFP4/HiF4 量化器；
`soscale.py` = RTN / ScaleSearch / GPTQ / SoScale / MSE+recovery；`qmodel.py` = 校准 + W4A4 推理层；
`eval_one.py` = lm-eval）。

| | 论文 | 本次 |
|---|---|---|
| Qwen3-8B，表 2（W4A4，3 格式 x 6 方法 + BF16） | 19 行 | 19/19 |
| Qwen3-8B，表 3（激活直接 RTN，"-w"） | 9 行 | 9/9 |
| Qwen3-8B，表 4 消融（MSE + recovery） | 3 行 | 3/3 |
| Qwen3-14B，表 2 + 3 | 28 行 | 16 行：BF16 + {RTN, GPTQ, ScaleSearch, SoScale, SoScale w/ Had.} x 3 格式。未跑（时间原因）：BlockRotation 及表 3 全部（12 行，只列论文值） |

每个数字都是完整的 7 任务 lm-eval（GSM8K 5-shot exact match，strict-match；HellaSwag / MMLU / ARC-C /
ARC-E / BoolQ / PIQA 0-shot `acc`；batch size 64），Avg. = 7 项均值 x 100，与论文 Avg. 列一致。
判定容差：Avg. +-1.0。

### 论文未写清的细节及取舍

| 细节 | 论文 | 本次选择（原因） |
|---|---|---|
| MXFP4 默认 scale | "默认 max-abs scaling"，E8M0 | OCP 规则 `2^(floor(log2 amax) - 2)`（amax 落在 [4, 8)，>6 截断） |
| NVFP4 scale | 每 16 个元素一个 E4M3 块 scale，FP32 tensor scale 固定 | tensor scale = `amax_T / (6*448)`；块 code = E4M3-RNE(`amax_b / (6 s_T)`)；权重按 tensor，激活按 token（"per-token dynamic"） |
| HiF4 | E1M2 payload，E6M2 + E1 + E1，64/8/4 | 按 HiF4 论文（arXiv 2602.11287）Algorithm 1：SF = Vmax * bf16(1/7) -> E6M2（RNE），REC = bf16(1/E6M2)，E1_8 = [V8*REC >= 4]，E1_16 = [V16*REC*2^-E1_8 >= 2]，S1P2 RNE 并截断到 1.75。SoScale 搜索 E6M2 code，两级 E1 随每个候选重新推导 |
| 候选窗口（"小的、格式相关的 offset 窗口"） | 图 2 画的是 `c0-2 .. c0+2` | MXFP4 E8M0 `[-2, +2]`；NVFP4 E4M3 code `[-2, +6]`（ScaleSearch 原论文默认，arXiv 2605.12464）；HiF4 E6M2 code `[-2, +4]`（+4 = 一个 binade）。ScaleSearch、SoScale 与激活规则用同一窗口 |
| 打分用的 Hessian | `H_b = H[I_b, I_b]`，`H = X^T X` | 不加阻尼的 H 取块内子矩阵（阻尼只进 U），照写实现 |
| 误差恢复 | Alg. 1：整块提交，`W_F -= E_Q U_QQ^-1 U_QF` | 照写实现（块**内部**不做逐列补偿）；128 列 lazy batch，单测证明结果等价 |
| 阻尼 lambda | "damping coefficient" | GPTQ 默认 0.01 * mean(diag H) |
| 校准 | 128 x 2048 token，"WikiText 第一个 shard" | WikiText-2-raw train，GPTQ 采样（seed 0）；逐 decoder 层顺序量化，层内 true-sequential（[q,k,v] -> o -> [gate,up] -> down）；第 l+1 层输入来自已量化的第 l 层；校准时激活保持 FP |
| 激活规则（主表 W4A4） | per-token，"element-wise MSE criterion" | per-token、逐块在同一窗口内做 MSE 搜索，用于表 2 的**所有**量化行（含 RTN/GPTQ/BlockRotation）；表 3 的 "-w" 行用默认（RTN）code |
| BlockRotation / "w/ Had." | 块 Hadamard（QuaRot / block rotation） | 归一化 Sylvester Hadamard，块大小 = 格式顶层块（32 / 16 / 64）；离线 `W <- W R`、`H <- R^T H R`，在线 `x <- x R` |
| GPTQ 基线 | GPTQ 风格，搭配在线激活规则 | 逐列 GPTQ，进入块时用默认（max-abs）code 并固定（GPTQ group 模式），校准与 SoScale 相同 |
| 量化范围 | transformer block 内的线性层 | q/k/v/o/gate/up/down（8B 共 252 层）；embedding、lm_head、norm 和 attention matmul 保持 BF16 |

### 结果小结（Qwen3-8B）

所有均值都用 GSM8K **strict-match**（见下文 "GSM8K filter"）。各格式组内排序（Avg.）：

| 格式 | 论文（表 2） | 本次 |
|---|---|---|
| MXFP4 | **SoScale w/ Had. 71.66** > SoScale 70.92 > GPTQ 70.89 > ScaleSearch 70.56 > RTN = BlockRot 69.71 | **SoScale w/ Had. 71.73** > SoScale 71.11 > ScaleSearch 70.46 > GPTQ 70.36 > RTN 70.25 > BlockRot 69.87 |
| NVFP4 | **SoScale 73.56** > SoScale w/ Had. 73.08 > ScaleSearch 72.81 > RTN 72.62 > GPTQ 72.57 > BlockRot 71.76 | **SoScale 73.38** ~ ScaleSearch 73.35 > GPTQ 73.09 > SoScale w/ Had. 73.04 > RTN 72.88 > BlockRot 71.59 |
| HiF4 | **SoScale w/ Had. 73.10** > SoScale 72.95 > GPTQ 72.89 > ScaleSearch 72.42 > BlockRot 72.15 > RTN 72.11 | **SoScale 73.22** > SoScale w/ Had. 73.01 > GPTQ 72.85 > BlockRot 72.48 > RTN 72.17 > ScaleSearch 72.11 |

- **复现成功的部分。** BF16 对上了（74.34 vs 74.31；HellaSwag 0.5713 = 0.5713），说明评测协议没问题。
  30 个量化 Qwen3-8B 配置全部落在论文 Avg. 的 +-1.0 内（最大偏差 0.54），其中 22 个在 +-0.35 内。
  每个格式组里最好的一行都是 SoScale 变体。最佳 SoScale 变体减去最强非 SoScale 行：MXFP4 +1.27（论文
  +0.77），HiF4 +0.37（论文 +0.21），NVFP4 +0.03（论文 +0.75，见下）。表 3（激活直接 RTN）也复现了：
  9 行都在 0.51 内，且和论文一样，SoScale-w w/ Had. 在每个格式里都是最好的 "-w" 行。表 4 的符号复现：
  MSE + recovery 相对 ScaleSearch 为 +0.26 / -0.28 / +0.65（MX / NV / HiF4；论文 +0.05 / -0.11 /
  +0.21），完整 SoScale 在三种格式下都胜过 MSE + recovery（+0.39 / +0.31 / +0.46；论文 +0.31 / +0.86 /
  +0.32）。
- **没复现的部分。**
  1. *NVFP4 下 SoScale 对 ScaleSearch。* 论文 +0.75，我们 +0.03（打平）。我们的 SoScale 与论文接近
     （-0.18），差距来自我们的 ScaleSearch 比论文高 0.54。这里 ScaleSearch 用的是它原论文给的 NVFP4 窗口
     `[-2, +6]`；如果论文跑 ScaleSearch 时用的是图 2 那种更窄的 `+-2` 窗口，基线会更弱。没有作者代码，
     无法确认。
  2. *HiF4 下 Hadamard 变体不是最好的*（SoScale 73.22 > w/ Had. 73.01；论文中 w/ Had. 高 0.15）。两边的差都在噪声内。
  3. *MXFP4 GPTQ* 比论文低 0.53（70.36 vs 70.89）。仍在容差内，但在我们这里 MXFP4 下 GPTQ 没有排在
     ScaleSearch 前面。
- **噪声。** 单次 7 任务 Avg. 的标准误约 0.3（主要来自 ARC-C、PIQA、GSM8K），相邻行 < ~0.5 的差别
  靠单次运行分辨不出来。论文自己的若干差距也在这个范围内（MXFP4 SoScale 对 GPTQ +0.03，HiF4 SoScale
  w/ Had. 对 SoScale +0.15），论文同样是单次运行。

### Qwen3-14B（表 2 子集）

| 格式 | 论文（表 2） | 本次 |
|---|---|---|
| BF16 | 76.98 | 76.97 |
| MXFP4 | **SoScale w/ Had. 74.80** > SoScale 74.79 > GPTQ 74.40 > ScaleSearch 74.16 > RTN 73.79 | **SoScale w/ Had. 74.77** > SoScale 74.69 > GPTQ 74.63 > ScaleSearch 74.01 > RTN 73.82 |
| NVFP4 | **SoScale w/ Had. 76.36** > SoScale 76.16 > ScaleSearch 75.65 > GPTQ 75.60 > RTN 75.17 | **SoScale w/ Had. 76.22** > SoScale 75.83 > ScaleSearch 75.61 > GPTQ 75.21 > RTN 75.02 |
| HiF4 | **SoScale 76.52** > SoScale w/ Had. 76.31 > GPTQ 76.13 > ScaleSearch 76.05 > RTN 75.93 | GPTQ 76.37 ~ **SoScale 76.31** > ScaleSearch 76.23 > SoScale w/ Had. 76.08 > RTN 75.96 |

15 个 14B 量化行都在论文值 0.39 以内，BF16 相差 0.01。MXFP4 和 NVFP4 的完整排序与论文一致。最佳
SoScale 变体减去最强基线：MXFP4 +0.14（论文 +0.40），NVFP4 +0.61（论文 +0.71），HiF4 -0.06（论文
+0.39）。HiF4 下五种方法总共只差 0.41，落在约 0.3 的单次运行噪声内，所以 GPTQ 在那里略胜 SoScale
不算真正的反转。论文标题性的 14B 最佳 SoScale 相对精度（BF16 的 97.17 % / 99.20 % / 99.40 %）在这里是
97.14 % / 99.03 % / 99.14 %。

### Qwen3-0.6B 冒烟扫描（WikiText-2 PPL，seqlen 2048，W4A4，MSE 激活）

在 8B 任务之前用来低成本验证流水线（`impl/sanity_ppl.sh`，日志在 `logs/sanity_compiled/`；BF16 = 20.97）。
越低越好。

| 格式 | RTN | ScaleSearch | GPTQ | MSE + rec. | **SoScale** | SoScale-cw（论文中没有） |
|---|---|---|---|---|---|---|
| MXFP4 | 32.92 | 33.01 | 28.21 | 28.70 | 28.72 | **27.72** |
| NVFP4 | 25.75 | 25.48 | 24.22 | 23.85 | 23.45 | **23.41** |
| HiF4 | 25.69 | 25.33 | 24.19 | **22.84** | **22.84** | 23.43 |

局部 MSE 搜索相对 RTN 几乎不改善 PPL，MXFP4 下反而变差，与论文图 1c 的说法一致；大的收益来自
Hessian 打分加误差恢复。"SoScale-cw" 是对恢复步骤的另一种理解：进入块时做 Hessian code 搜索，然后在块
**内部**做 GPTQ 逐列恢复。Algorithm 1 没有块内补偿，所以 8B/14B 的所有行都用论文原样的变体。这个探针
显示，块内补偿对 MXFP4（32 元素块、只有 2 的幂 scale）有帮助，对 HiF4 没有。这可能解释了论文里为什么原样
SoScale 在 MXFP4 下只和 GPTQ 打平。

### 偏差与注意事项

- **推理是模拟的（fake quant）。** payload x scale 的值存成 BF16，再用 BF16 GEMM（fp32 累加）相乘。
  三种格式的整数部分在 bf16 中都能精确表示；NVFP4 的 FP32 tensor/token scale 乘在 GEMM 输出上，和 NVFP4
  kernel 的 epilogue 一样。全程不涉及 FP4 kernel，因此没有 kernel 耦合风险
  （verify-fromscratch-fidelity Part B 不适用；Part A 检查项见 `setup_patches/scaffold_0.txt`）。
- **激活量化器经过 `torch.compile`**（eager 在 GSM8K decode 上慢约 10 倍）。Inductor 会把 `exp2` 近似计算，
  还会省掉 `.to(bf16)` 往返，所以这两处都改成了按位精确的整数构造。编译版和 eager 版仍有约 5e-6 的元素
  不同（取整/搜索打平），MSE 完全相同。Qwen3-0.6B 扫描在 eager（`logs/sanity/`）和编译版
  （`logs/sanity_compiled/`）之间相差不超过 0.1 PPL。
- **中途改了 Cholesky 精度。** 有一个块 Hadamard 的 HiF4 任务在 fp32 下遇到了旋转后 Hessian 非正定，之后
  分解改为 fp64，并加上 GPTQ 式的 10 倍阻尼回退（commit de91975）。在此之前量化的权重用的是 fp32 分解：
  8B mxfp4-{soscale, soscale-had, gptq}、nvfp4-{soscale, soscale-had}、hif4-{soscale, soscale-had}
  （对应 "-w" 行复用这些权重）。mxfp4-mserec 恰好在切换时启动，大概率用的是 fp64。算法相同，只有舍入误差不同。
- **重跑。** `qwen3-8b-nvfp4-soscale-had` 第一次在 GSM8K prefill 时 OOM（加了激活搜索的按行分块后修复）；
  `qwen3-8b-hif4-soscale-had` 第一次碰到 fp32 Cholesky 失败。两者都从缓存的权重重跑：NVFP4 的权重在第一次
  OOM 之前已经保存，HiF4 的权重来自成功量化了同样层的 `-w` 孪生任务。
- **GPU 共享。** 任务只跑在 8 卡 MI300X 节点的 GPU 4 和 6 上，启动时这两张卡空闲（0 %、约 0.3 GB、无进程）。
  后来另一位用户的小型 CI `pytest` 进程出现在这两张卡上；我们的进程把显存分配上限设为 45 %
  （`SOSCALE_MEM_FRAC`）给他们留空间。
- **GSM8K filter（在第一批结果出来后改过）。** lm-eval 同时报告 strict-match 和 flexible-extract，每个
  `stdout.log` 都打印了两者。第一批运行用 flexible-extract 求均值，因为它在 8B BF16 上略接近
  （0.8795 vs 论文 0.8810；strict 0.8757）。Qwen3-14B 定案为 **strict-match**：14B BF16 strict = 0.8840
  vs 论文 0.8863，而 flexible = 0.8279。flexible-extract 取的是生成里的*最后一个*数字，14B 在
  `#### answer` 行之后还会继续生成，这也解释了起初在 14B 量化行上看到的 GSM8K 差距（例如 MXFP4 SoScale
  w/ Had.：strict 0.8666 vs 论文 0.8658，flexible 0.7316）。因此判定指标是 `avg_acc_strict`。对切换前
  跑完的任务，`impl/rescore.py` 从原始的逐任务行推导出它，并带标记追加到日志末尾；原来的 flexible-extract
  均值仍以 `avg_acc:` / `avg_acc_flexible:` 留在日志里。在 8B 上切换只让 Avg. 变动 <= 0.11，唯一例外是
  NVFP4 BlockRotation（70.70 -> 71.59；flexible-extract 错误解析了它的 GSM8K 生成）。


## 资源占用(每个 config)
| model | config | 时长 | 峰值显存 |
|---|---|---|---|
| Qwen/Qwen3-8B | BF16 | 8.2 min | — |
| Qwen/Qwen3-8B | MXFP4 | 31.1 min | — |
| Qwen/Qwen3-8B | MXFP4 | 49.3 min | — |
| Qwen/Qwen3-8B | MXFP4 | 40.0 min | — |
| Qwen/Qwen3-8B | MXFP4 | 30.1 min | — |
| Qwen/Qwen3-8B | MXFP4 | 35.6 min | — |
| Qwen/Qwen3-8B | MXFP4 | 48.5 min | — |
| Qwen/Qwen3-8B | NVFP4 | 41.6 min | — |
| Qwen/Qwen3-8B | NVFP4 | 56.7 min | — |
| Qwen/Qwen3-8B | NVFP4 | 56.4 min | — |
| Qwen/Qwen3-8B | NVFP4 | 49.0 min | — |
| Qwen/Qwen3-8B | NVFP4 | 43.8 min | — |
| Qwen/Qwen3-8B | NVFP4 | 58.9 min | — |
| Qwen/Qwen3-8B | HiF4 | 34.5 min | — |
| Qwen/Qwen3-8B | HiF4 | 44.8 min | — |
| Qwen/Qwen3-8B | HiF4 | 39.0 min | — |
| Qwen/Qwen3-8B | HiF4 | 33.1 min | — |
| Qwen/Qwen3-8B | HiF4 | 38.1 min | — |
| Qwen/Qwen3-8B | HiF4 | 45.5 min | — |
| Qwen/Qwen3-8B | MXFP4 | 31.2 min | — |
| Qwen/Qwen3-8B | MXFP4 | 26.3 min | — |
| Qwen/Qwen3-8B | MXFP4 | 32.7 min | — |
| Qwen/Qwen3-8B | NVFP4 | 27.9 min | — |
| Qwen/Qwen3-8B | NVFP4 | 35.7 min | — |
| Qwen/Qwen3-8B | NVFP4 | 41.0 min | — |
| Qwen/Qwen3-8B | HiF4 | 25.1 min | — |
| Qwen/Qwen3-8B | HiF4 | 29.2 min | — |
| Qwen/Qwen3-8B | HiF4 | 34.0 min | — |
| Qwen/Qwen3-14B | BF16 | 10.2 min | — |
| Qwen/Qwen3-14B | MXFP4 | 57.2 min | — |
| Qwen/Qwen3-14B | MXFP4 | 1.1 h | — |
| Qwen/Qwen3-14B | MXFP4 | 54.5 min | — |
| Qwen/Qwen3-14B | MXFP4 | 1.1 h | — |
| Qwen/Qwen3-14B | MXFP4 | 1.3 h | — |
| Qwen/Qwen3-14B | NVFP4 | 1.1 h | — |
| Qwen/Qwen3-14B | NVFP4 | 1.6 h | — |
| Qwen/Qwen3-14B | NVFP4 | 48.7 min | — |
| Qwen/Qwen3-14B | NVFP4 | 1.4 h | — |
| Qwen/Qwen3-14B | NVFP4 | 1.5 h | — |
| Qwen/Qwen3-14B | HiF4 | 53.8 min | — |
| Qwen/Qwen3-14B | HiF4 | 1.1 h | — |
| Qwen/Qwen3-14B | HiF4 | 49.4 min | — |
| Qwen/Qwen3-14B | HiF4 | 1.1 h | — |
| Qwen/Qwen3-14B | HiF4 | 1.3 h | — |
| Qwen/Qwen3-8B | MXFP4 | 37.5 min | — |
| Qwen/Qwen3-8B | NVFP4 | 50.5 min | — |
| Qwen/Qwen3-8B | HiF4 | 48.5 min | — |



## 各任务原始分数
**qwen3-8b-bf16**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5572|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5683|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8354|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8068|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8676|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5713|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7489|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7295|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7671|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7737|±  |   N/A|

**qwen3-8b-mxfp4-rtn**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5119|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5145|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7858|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7302|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8541|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5257|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.6980|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6693|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7497|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7476|±  |   N/A|

**qwen3-8b-mxfp4-gptq**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.4957|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5188|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7866|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7597|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8489|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5299|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.6976|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6851|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7476|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7454|±  |   N/A|

**qwen3-8b-mxfp4-blockrot**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5085|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5051|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7896|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7593|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8560|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5347|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7086|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6703|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7508|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7519|±  |   N/A|

**qwen3-8b-mxfp4-scalesearch**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5026|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5145|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7828|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7391|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8502|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5335|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7088|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6805|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7514|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7584|±  |   N/A|

**qwen3-8b-mxfp4-soscale**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5265|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5239|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7988|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7753|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8517|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5369|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7099|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6901|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7497|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7492|±  |   N/A|

**qwen3-8b-mxfp4-soscale-had**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5043|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5401|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8131|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7799|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8599|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5468|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7192|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7032|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7535|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7671|±  |   N/A|

**qwen3-8b-nvfp4-rtn**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5333|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5486|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8211|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7971|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8602|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5570|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7332|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7119|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7666|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7655|±  |   N/A|

**qwen3-8b-nvfp4-gptq**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5435|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5597|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8258|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7976|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8621|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5552|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7329|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7095|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7606|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7699|±  |   N/A|

**qwen3-8b-nvfp4-blockrot**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5068|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5333|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8056|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7765|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8538|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5407|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7159|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7072|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7661|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7650|±  |   N/A|

**qwen3-8b-nvfp4-scalesearch**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5529|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5717|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8258|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8072|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8609|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5558|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7348|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7107|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7628|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7601|±  |   N/A|

**qwen3-8b-nvfp4-soscale**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5495|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5623|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8266|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8009|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8651|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5563|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7339|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7168|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7573|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7715|±  |   N/A|

**qwen3-8b-nvfp4-soscale-had**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5410|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5572|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8165|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8005|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8624|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5577|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7338|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7135|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7546|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7704|±  |   N/A|

**qwen3-8b-hif4-rtn**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5111|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5290|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8110|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7731|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8639|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5540|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7356|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7057|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7568|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7682|±  |   N/A|

**qwen3-8b-hif4-gptq**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5299|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5469|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8203|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7765|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8575|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5570|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7367|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7131|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7601|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7644|±  |   N/A|

**qwen3-8b-hif4-blockrot**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5111|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5282|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8114|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7799|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8676|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5568|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7301|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7106|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7595|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7726|±  |   N/A|

**qwen3-8b-hif4-scalesearch**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5145|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5213|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7955|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7689|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8535|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5614|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7365|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7056|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7546|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7612|±  |   N/A|

**qwen3-8b-hif4-soscale**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5358|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5572|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8173|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7917|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8661|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5564|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7327|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7131|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7639|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7666|±  |   N/A|

**qwen3-8b-hif4-soscale-had**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5350|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5512|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8098|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7934|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8630|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5561|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7363|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7202|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7617|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7845|±  |   N/A|

**qwen3-8b-mxfp4-scalesearch-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.4881|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5060|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7774|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7323|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8526|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5265|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7012|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6680|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7394|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7416|±  |   N/A|

**qwen3-8b-mxfp4-soscale-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5077|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5230|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.7921|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7630|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8557|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5315|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7002|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6822|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7448|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7476|±  |   N/A|

**qwen3-8b-mxfp4-soscale-had-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5282|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5418|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8098|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7896|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8612|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5467|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7208|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7007|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7437|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7590|±  |   N/A|

**qwen3-8b-nvfp4-scalesearch-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5341|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5495|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8178|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8077|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8667|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5553|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7304|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7097|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7628|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7650|±  |   N/A|

**qwen3-8b-nvfp4-soscale-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5410|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5580|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8232|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8043|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8615|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5545|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7307|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7133|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7639|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7731|±  |   N/A|

**qwen3-8b-nvfp4-soscale-had-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5495|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5623|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8262|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7912|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8596|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5553|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7320|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7095|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7644|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7671|±  |   N/A|

**qwen3-8b-hif4-scalesearch-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5128|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5196|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8098|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7689|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8593|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5569|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7319|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7059|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7535|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7622|±  |   N/A|

**qwen3-8b-hif4-soscale-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5239|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5461|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8215|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7934|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8636|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5533|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7340|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7099|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7557|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7688|±  |   N/A|

**qwen3-8b-hif4-soscale-had-w**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5384|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5503|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8199|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7904|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8657|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5588|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7369|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7159|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7612|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7802|±  |   N/A|

**qwen3-14b-bf16**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5896|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.6015|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8413|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8283|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8927|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.6083|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7890|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7713|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.8009|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7987|±  |   N/A|

**qwen3-14b-mxfp4-rtn**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5555|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5742|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8098|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7950|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8737|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5793|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7569|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7282|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7671|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7780|±  |   N/A|

**qwen3-14b-mxfp4-gptq**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5580|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5742|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8249|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8131|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8841|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5764|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7522|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7357|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7693|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7775|±  |   N/A|

**qwen3-14b-mxfp4-scalesearch**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5589|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5794|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8186|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8005|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8706|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5844|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7654|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7305|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7704|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7704|±  |   N/A|

**qwen3-14b-mxfp4-soscale**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5623|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5862|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8211|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7992|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8896|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5823|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7632|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7340|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7753|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7824|±  |   N/A|

**qwen3-14b-mxfp4-soscale-had**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5427|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5794|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8300|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8114|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8829|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5877|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7678|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7488|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7753|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7916|±  |   N/A|

**qwen3-14b-nvfp4-rtn**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5452|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5870|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8186|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8018|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8865|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5953|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7805|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7574|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7905|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7998|±  |   N/A|

**qwen3-14b-nvfp4-gptq**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5700|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.6032|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8329|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8194|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8920|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.6004|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7793|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7460|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7851|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7878|±  |   N/A|

**qwen3-14b-nvfp4-scalesearch**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5725|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5922|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8295|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8228|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8878|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5988|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7846|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7572|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7889|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7954|±  |   N/A|

**qwen3-14b-nvfp4-soscale**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5717|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5973|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8291|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8148|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8881|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5985|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7794|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7559|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7835|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7982|±  |   N/A|

**qwen3-14b-nvfp4-soscale-had**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5734|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5904|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8346|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8253|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8887|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5983|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7770|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7605|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7911|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7900|±  |   N/A|

**qwen3-14b-hif4-rtn**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5640|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5947|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8342|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8249|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8893|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.6006|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7857|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7542|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7889|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7992|±  |   N/A|

**qwen3-14b-hif4-gptq**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5845|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.6049|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8380|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8304|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8875|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5970|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7786|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7579|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7856|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7943|±  |   N/A|

**qwen3-14b-hif4-scalesearch**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5811|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.6084|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8321|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8199|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8899|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5999|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7797|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7582|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7954|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7982|±  |   N/A|

**qwen3-14b-hif4-soscale**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5734|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5998|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8426|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8258|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8951|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5958|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7795|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7586|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7867|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7960|±  |   N/A|

**qwen3-14b-hif4-soscale-had**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5725|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5887|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8367|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8157|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8887|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5999|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7785|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7604|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7889|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7949|±  |   N/A|

**qwen3-8b-mxfp4-mserec**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5085|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5205|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8056|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7635|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8511|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5343|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7008|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.6877|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7378|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7492|±  |   N/A|

**qwen3-8b-nvfp4-mserec**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5358|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5486|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8199|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.8072|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8645|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5580|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7353|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7145|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7557|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7682|±  |   N/A|

**qwen3-8b-hif4-mserec**

|                 Tasks                 |Version|Filter|n-shot| Metric |   |Value |   |Stderr|
|---------------------------------------|------:|------|-----:|--------|---|-----:|---|------|
|arc_challenge                          |      1|none  |     0|acc     |↑  |0.5162|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.5384|±  |   N/A|
|arc_easy                               |      1|none  |     0|acc     |↑  |0.8140|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7925|±  |   N/A|
|boolq                                  |      2|none  |     0|acc     |↑  |0.8636|±  |   N/A|
|hellaswag                              |      1|none  |     0|acc     |↑  |0.5564|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7349|±  |   N/A|
|mmlu                                   |      2|none  |      |acc     |↑  |0.7139|±  |   N/A|
|piqa                                   |      1|none  |     0|acc     |↑  |0.7595|±  |   N/A|
|                                       |       |none  |     0|acc_norm|↑  |0.7769|±  |   N/A|


## 复算脚本(每个 config)
**Qwen/Qwen3-8B · BF16**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-bf16/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-bf16
```

**Qwen/Qwen3-8B · MXFP4 · RTN**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-rtn/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-rtn
```

**Qwen/Qwen3-8B · MXFP4 · GPTQ**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-gptq/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-gptq
```

**Qwen/Qwen3-8B · MXFP4 · BlockRotation**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-blockrot/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-blockrot
```

**Qwen/Qwen3-8B · MXFP4 · ScaleSearch**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-scalesearch/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-scalesearch
```

**Qwen/Qwen3-8B · MXFP4 · SoScale**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-soscale/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-soscale
```

**Qwen/Qwen3-8B · MXFP4 · SoScale w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-soscale-had/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-soscale-had
```

**Qwen/Qwen3-8B · NVFP4 · RTN**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-rtn/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-rtn
```

**Qwen/Qwen3-8B · NVFP4 · GPTQ**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-gptq/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-gptq
```

**Qwen/Qwen3-8B · NVFP4 · BlockRotation**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-blockrot/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-blockrot
```

**Qwen/Qwen3-8B · NVFP4 · ScaleSearch**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-scalesearch/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-scalesearch
```

**Qwen/Qwen3-8B · NVFP4 · SoScale**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-soscale/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-soscale
```

**Qwen/Qwen3-8B · NVFP4 · SoScale w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-soscale-had/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-soscale-had
```

**Qwen/Qwen3-8B · HiF4 · RTN**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-rtn/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-rtn
```

**Qwen/Qwen3-8B · HiF4 · GPTQ**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-gptq/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-gptq
```

**Qwen/Qwen3-8B · HiF4 · BlockRotation**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-blockrot/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-blockrot
```

**Qwen/Qwen3-8B · HiF4 · ScaleSearch**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-scalesearch/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-scalesearch
```

**Qwen/Qwen3-8B · HiF4 · SoScale**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-soscale/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-soscale
```

**Qwen/Qwen3-8B · HiF4 · SoScale w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-soscale-had/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-soscale-had
```

**Qwen/Qwen3-8B · MXFP4 · ScaleSearch-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-scalesearch-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-scalesearch-w
```

**Qwen/Qwen3-8B · MXFP4 · SoScale-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-soscale-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-soscale-w
```

**Qwen/Qwen3-8B · MXFP4 · SoScale-w w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-soscale-had-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-soscale-had-w
```

**Qwen/Qwen3-8B · NVFP4 · ScaleSearch-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-scalesearch-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-scalesearch-w
```

**Qwen/Qwen3-8B · NVFP4 · SoScale-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-soscale-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-soscale-w
```

**Qwen/Qwen3-8B · NVFP4 · SoScale-w w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-soscale-had-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-soscale-had-w
```

**Qwen/Qwen3-8B · HiF4 · ScaleSearch-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-scalesearch-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-scalesearch-w
```

**Qwen/Qwen3-8B · HiF4 · SoScale-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-soscale-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-soscale-w
```

**Qwen/Qwen3-8B · HiF4 · SoScale-w w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-soscale-had-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-soscale-had-w
```

**Qwen/Qwen3-14B · BF16**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-bf16/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-bf16
```

**Qwen/Qwen3-14B · MXFP4 · RTN**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-rtn/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-rtn
```

**Qwen/Qwen3-14B · MXFP4 · GPTQ**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-gptq/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-gptq
```

**Qwen/Qwen3-14B · MXFP4 · BlockRotation**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-blockrot/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-blockrot
```

**Qwen/Qwen3-14B · MXFP4 · ScaleSearch**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-scalesearch/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-scalesearch
```

**Qwen/Qwen3-14B · MXFP4 · SoScale**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-soscale/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-soscale
```

**Qwen/Qwen3-14B · MXFP4 · SoScale w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-soscale-had/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-soscale-had
```

**Qwen/Qwen3-14B · NVFP4 · RTN**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-rtn/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-rtn
```

**Qwen/Qwen3-14B · NVFP4 · GPTQ**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-gptq/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-gptq
```

**Qwen/Qwen3-14B · NVFP4 · BlockRotation**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-blockrot/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-blockrot
```

**Qwen/Qwen3-14B · NVFP4 · ScaleSearch**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-scalesearch/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-scalesearch
```

**Qwen/Qwen3-14B · NVFP4 · SoScale**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-soscale/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-soscale
```

**Qwen/Qwen3-14B · NVFP4 · SoScale w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-soscale-had/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-soscale-had
```

**Qwen/Qwen3-14B · HiF4 · RTN**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-rtn/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-rtn
```

**Qwen/Qwen3-14B · HiF4 · GPTQ**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-gptq/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-gptq
```

**Qwen/Qwen3-14B · HiF4 · BlockRotation**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-blockrot/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-blockrot
```

**Qwen/Qwen3-14B · HiF4 · ScaleSearch**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-scalesearch/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-scalesearch
```

**Qwen/Qwen3-14B · HiF4 · SoScale**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-soscale/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-soscale
```

**Qwen/Qwen3-14B · HiF4 · SoScale w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-soscale-had/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-soscale-had
```

**Qwen/Qwen3-14B · MXFP4 · ScaleSearch-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-scalesearch-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-scalesearch-w
```

**Qwen/Qwen3-14B · MXFP4 · SoScale-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-soscale-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-soscale-w
```

**Qwen/Qwen3-14B · MXFP4 · SoScale-w w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-mxfp4-soscale-had-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-mxfp4-soscale-had-w
```

**Qwen/Qwen3-14B · NVFP4 · ScaleSearch-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-scalesearch-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-scalesearch-w
```

**Qwen/Qwen3-14B · NVFP4 · SoScale-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-soscale-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-soscale-w
```

**Qwen/Qwen3-14B · NVFP4 · SoScale-w w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-nvfp4-soscale-had-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-nvfp4-soscale-had-w
```

**Qwen/Qwen3-14B · HiF4 · ScaleSearch-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-scalesearch-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-scalesearch-w
```

**Qwen/Qwen3-14B · HiF4 · SoScale-w**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-soscale-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-soscale-w
```

**Qwen/Qwen3-14B · HiF4 · SoScale-w w/ Had.**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-14b-hif4-soscale-had-w/stdout.log`

```bash
bash impl/run_eval.sh qwen3-14b-hif4-soscale-had-w
```

**Qwen/Qwen3-8B · MXFP4 · MSE + recovery**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-mxfp4-mserec/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-mxfp4-mserec
```

**Qwen/Qwen3-8B · NVFP4 · MSE + recovery**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-nvfp4-mserec/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-nvfp4-mserec
```

**Qwen/Qwen3-8B · HiF4 · MSE + recovery**
`runs/SoScale-2611.16426-20261201-104621/claims/qwen3-8b-hif4-mserec/stdout.log`

```bash
bash impl/run_eval.sh qwen3-8b-hif4-mserec
```
