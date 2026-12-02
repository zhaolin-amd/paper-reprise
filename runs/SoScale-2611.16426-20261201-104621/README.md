# Reproduction Report: SoScale-2611.16426

- **Paper:** [SoScale: Second-Order Scale Search for FP4 Quantization](https://arxiv.org/abs/2611.16426) (arXiv:2611.16426)
- **Repo:** (no official repo)
- **Environment:** ROCm 7.1.25424 / torch 2.10.0+rocm7.1 / transformers 5.12.1 / lm_eval 0.4.11

| model | config | algorithm | metric | paper | measured | verdict | reason |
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
| Qwen/Qwen3-14B | MXFP4 | BlockRotation | avg_acc_strict | 73.82 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | MXFP4 | ScaleSearch | avg_acc_strict | 74.16 | 74.01(-0.15) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | SoScale | avg_acc_strict | 74.79 | 74.69(-0.1) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | SoScale w/ Had. | avg_acc_strict | 74.8 | 74.77(-0.03) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | RTN | avg_acc_strict | 75.17 | 75.02(-0.15) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | GPTQ | avg_acc_strict | 75.6 | 75.21(-0.39) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | BlockRotation | avg_acc_strict | 74.8 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | NVFP4 | ScaleSearch | avg_acc_strict | 75.65 | 75.61(-0.04) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | SoScale | avg_acc_strict | 76.16 | 75.83(-0.33) | MATCH | — |
| Qwen/Qwen3-14B | NVFP4 | SoScale w/ Had. | avg_acc_strict | 76.36 | 76.22(-0.14) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | RTN | avg_acc_strict | 75.93 | 75.96(+0.03) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | GPTQ | avg_acc_strict | 76.13 | 76.37(+0.24) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | BlockRotation | avg_acc_strict | 75.99 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | HiF4 | ScaleSearch | avg_acc_strict | 76.05 | 76.23(+0.18) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | SoScale | avg_acc_strict | 76.52 | 76.31(-0.21) | MATCH | — |
| Qwen/Qwen3-14B | HiF4 | SoScale w/ Had. | avg_acc_strict | 76.31 | 76.08(-0.23) | MATCH | — |
| Qwen/Qwen3-14B | MXFP4 | ScaleSearch-w | avg_acc_strict | 73.65 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | MXFP4 | SoScale-w | avg_acc_strict | 74.72 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | MXFP4 | SoScale-w w/ Had. | avg_acc_strict | 74.92 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | NVFP4 | ScaleSearch-w | avg_acc_strict | 75.56 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | NVFP4 | SoScale-w | avg_acc_strict | 76.01 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | NVFP4 | SoScale-w w/ Had. | avg_acc_strict | 76.09 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | HiF4 | ScaleSearch-w | avg_acc_strict | 75.8 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | HiF4 | SoScale-w | avg_acc_strict | 76.17 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-14B | HiF4 | SoScale-w w/ Had. | avg_acc_strict | 76.62 | — | — | paper reference, not reproduced |
| Qwen/Qwen3-8B | MXFP4 | MSE + recovery | avg_acc_strict | 70.61 | 70.72(+0.11) | MATCH | — |
| Qwen/Qwen3-8B | NVFP4 | MSE + recovery | avg_acc_strict | 72.7 | 73.07(+0.37) | MATCH | — |
| Qwen/Qwen3-8B | HiF4 | MSE + recovery | avg_acc_strict | 72.63 | 72.76(+0.13) | MATCH | — |

## Conclusion
- 59 claims: MATCH 47 · PARTIAL 0 · FAIL 0 · BLOCKED 12.
- 12 BLOCKED produced no comparable value (see each reason) — not 'failed to reproduce'.

## Analysis
### Algorithm overview

![SoScale algorithm overview](figures/soscale_overview.png)

SoScale keeps the FP4 payload rounding of each format unchanged and only picks *which legal
scale code* each weight block uses. Per FP4 block Q it scores a small window of codes around
the default max-abs code with the Hessian-weighted error `e^T H_QQ e` (instead of local MSE),
commits the best code per row, and propagates the block error to the not-yet-quantized
columns with the GPTQ back-substitution `W_F -= E_Q U_QQ^{-1} U_QF`, so later searches run
on compensated weights.

### Scope

No official code. Everything is a from-scratch PyTorch implementation in `impl/`
(`formats.py` = MXFP4/NVFP4/HiF4 quantizers, `soscale.py` = RTN / ScaleSearch / GPTQ /
SoScale / MSE+recovery, `qmodel.py` = calibration + W4A4 eval layer, `eval_one.py` = lm-eval).

| | Paper | This run |
|---|---|---|
| Qwen3-8B, Table 2 (W4A4, 3 formats x 6 methods + BF16) | 19 rows | 19/19 |
| Qwen3-8B, Table 3 (direct RTN activations, "-w") | 9 rows | 9/9 |
| Qwen3-8B, Table 4 ablation (MSE + recovery) | 3 rows | 3/3 |
| Qwen3-14B, Tables 2 + 3 | 28 rows | 16 rows: BF16 + {RTN, GPTQ, ScaleSearch, SoScale, SoScale w/ Had.} x 3 formats. Not run (time): BlockRotation and all of Table 3 (12 rows, shown as paper reference) |

Every number is a full 7-task lm-eval run (GSM8K 5-shot exact match, flexible-extract;
HellaSwag / MMLU / ARC-C / ARC-E / BoolQ / PIQA 0-shot `acc`; batch size 64); Avg. = mean
of the 7 scores x 100, i.e. the paper's Avg. column. Grader tolerance: +-1.0 point on Avg.

### Implementation choices for under-specified details

| Detail | Paper says | Chosen here (why) |
|---|---|---|
| MXFP4 default scale | "default maximum-absolute-value scaling", E8M0 | OCP rule `2^(floor(log2 amax) - 2)` (amax mapped into [4, 8), values > 6 clip) |
| NVFP4 scales | E4M3 block scale per 16, FP32 tensor scale kept fixed | tensor scale `amax_T / (6*448)`; block code = E4M3-RNE(`amax_b / (6 s_T)`); weights per-tensor, activations per-token ("per-token dynamic") |
| HiF4 | E1M2 payload, E6M2 + E1 + E1, 64/8/4 | Algorithm 1 of the HiF4 paper (arXiv 2602.11287): SF = Vmax * bf16(1/7) -> E6M2 (RNE), REC = bf16(1/E6M2), E1_8 = [V8*REC >= 4], E1_16 = [V16*REC*2^-E1_8 >= 2], S1P2 RNE + clamp 1.75. SoScale searches the E6M2 code and re-derives both E1 levels per candidate |
| Candidate window ("small format-specific offset window") | Fig. 2 draws `c0-2 .. c0+2` | MXFP4 E8M0 `[-2, +2]`; NVFP4 E4M3 codes `[-2, +6]` (ScaleSearch's own default, arXiv 2605.12464); HiF4 E6M2 codes `[-2, +4]` (+4 = one binade). Same window for ScaleSearch, SoScale and the activation rule |
| Hessian in the score | `H_b = H[I_b, I_b]`, `H = X^T X` | undamped H restricted to the block (damping only enters U), as written |
| Recovery | Alg. 1: commit the whole block, `W_F -= E_Q U_QQ^-1 U_QF` | implemented literally (no column-wise compensation *inside* a block); 128-column lazy batches, provably identical (unit test) |
| Damping lambda | "damping coefficient" | GPTQ default 0.01 * mean(diag H) |
| Calibration | 128 x 2048 tokens, "first WikiText shard" | WikiText-2-raw train, GPTQ sampler (seed 0); sequential over decoder layers, true-sequential inside a layer ([q,k,v] -> o -> [gate,up] -> down); inputs of layer l+1 come from the quantized layer l; FP activations during calibration |
| Activation rule (main W4A4) | per-token, "element-wise MSE criterion" | per-token, per-block MSE search over the same window, applied to *all* quantized rows of Table 2 (RTN/GPTQ/BlockRotation included); Table 3 "-w" rows use the default (RTN) code |
| BlockRotation / "w/ Had." | block Hadamard (QuaRot / block rotation) | normalized Sylvester Hadamard, block = the format's top-level block (32 / 16 / 64); `W <- W R`, `H <- R^T H R` offline, `x <- x R` online |
| GPTQ baseline | GPTQ-style, paired with the online act rule | column-wise GPTQ, default (max-abs) codes fixed when a block is entered (GPTQ group mode), same calibration as SoScale |
| What is quantized | linear layers inside transformer blocks | q/k/v/o/gate/up/down (252 layers for 8B); embeddings, lm_head, norms and attention matmuls stay BF16 |

### Results summary (Qwen3-8B)

All averages use GSM8K **strict-match** (see "GSM8K filter" below). Ranking inside each format
group (Avg.):

| Format | Paper (Table 2) | Ours |
|---|---|---|
| MXFP4 | **SoScale w/ Had. 71.66** > SoScale 70.92 > GPTQ 70.89 > ScaleSearch 70.56 > RTN = BlockRot 69.71 | **SoScale w/ Had. 71.73** > SoScale 71.11 > ScaleSearch 70.46 > GPTQ 70.36 > RTN 70.25 > BlockRot 69.87 |
| NVFP4 | **SoScale 73.56** > SoScale w/ Had. 73.08 > ScaleSearch 72.81 > RTN 72.62 > GPTQ 72.57 > BlockRot 71.76 | **SoScale 73.38** ~ ScaleSearch 73.35 > GPTQ 73.09 > SoScale w/ Had. 73.04 > RTN 72.88 > BlockRot 71.59 |
| HiF4 | **SoScale w/ Had. 73.10** > SoScale 72.95 > GPTQ 72.89 > ScaleSearch 72.42 > BlockRot 72.15 > RTN 72.11 | **SoScale 73.22** > SoScale w/ Had. 73.01 > GPTQ 72.85 > BlockRot 72.48 > RTN 72.17 > ScaleSearch 72.11 |

- **What reproduces.** BF16 matches (74.34 vs 74.31; HellaSwag 0.5713 = 0.5713), which validates
  the eval protocol. All 30 quantized Qwen3-8B configs land within +-1.0 of the paper's Avg.
  (largest gap 0.54); 22 of them are within +-0.35. A SoScale variant is the best row in every
  format group. Best SoScale variant minus the strongest non-SoScale row: MXFP4 +1.27 (paper
  +0.77), HiF4 +0.37 (paper +0.21), NVFP4 +0.03 (paper +0.75, see below).
  Table 3 (direct RTN activations) reproduces: all 9 rows within 0.51, and SoScale-w w/ Had. is
  the best "-w" row in every format, as in the paper. Table 4 reproduces in sign: MSE + recovery
  vs ScaleSearch is +0.26 / -0.28 / +0.65 (MX / NV / HiF4; paper +0.05 / -0.11 / +0.21), and full
  SoScale beats MSE + recovery in all three formats (+0.39 / +0.31 / +0.46; paper +0.31 / +0.86 /
  +0.32).
- **What does not reproduce.**
  1. *NVFP4, SoScale vs ScaleSearch.* Paper: +0.75; ours: +0.03 (a tie). Our SoScale is close to
     the paper (-0.18); the gap comes from our ScaleSearch being 0.54 above the paper's.
     ScaleSearch here uses its own published NVFP4 window `[-2, +6]`. If the paper ran it with the
     narrower `+-2` window of its Fig. 2, its baseline would be weaker. This cannot be checked
     without the authors' code.
  2. *Hadamard is not the best HiF4 variant here* (SoScale 73.22 > w/ Had. 73.01; paper has w/ Had.
     +0.15). Both gaps are inside the noise.
  3. *MXFP4 GPTQ* is 0.53 below the paper (70.36 vs 70.89). That is within tolerance, but in our
     run GPTQ is not ahead of ScaleSearch under MXFP4.
- **Noise.** One 7-task Avg. has a standard error of ~0.3 points (ARC-C, PIQA and GSM8K
  dominate), so differences under ~0.5 between neighbouring rows cannot be resolved from a single
  run. That includes several of the paper's own margins (MXFP4 SoScale vs GPTQ +0.03, HiF4
  SoScale w/ Had. vs SoScale +0.15). The paper also reports single runs.

### Qwen3-14B (Table 2 subset)

| Format | Paper (Table 2) | Ours |
|---|---|---|
| BF16 | 76.98 | 76.97 |
| MXFP4 | **SoScale w/ Had. 74.80** > SoScale 74.79 > GPTQ 74.40 > ScaleSearch 74.16 > RTN 73.79 | **SoScale w/ Had. 74.77** > SoScale 74.69 > GPTQ 74.63 > ScaleSearch 74.01 > RTN 73.82 |
| NVFP4 | **SoScale w/ Had. 76.36** > SoScale 76.16 > ScaleSearch 75.65 > GPTQ 75.60 > RTN 75.17 | **SoScale w/ Had. 76.22** > SoScale 75.83 > ScaleSearch 75.61 > GPTQ 75.21 > RTN 75.02 |
| HiF4 | **SoScale 76.52** > SoScale w/ Had. 76.31 > GPTQ 76.13 > ScaleSearch 76.05 > RTN 75.93 | GPTQ 76.37 ~ **SoScale 76.31** > ScaleSearch 76.23 > SoScale w/ Had. 76.08 > RTN 75.96 |

All 15 quantized 14B rows are within 0.39 of the paper. BF16 matches to 0.01. MXFP4 and NVFP4
reproduce the paper's full ordering. Best SoScale variant minus the strongest baseline: MXFP4
+0.14 (paper +0.40), NVFP4 +0.61 (paper +0.71), HiF4 -0.06 (paper +0.39). Under HiF4 the five
methods span only 0.41 points, inside the ~0.3-point single-run noise, so GPTQ edging out SoScale
there is not a meaningful reversal. The paper's headline relative accuracies for the best 14B
SoScale variant (97.17 % / 99.20 % / 99.40 % of BF16) come out as 97.14 % / 99.03 % / 99.14 %.

### Qwen3-0.6B sanity sweep (WikiText-2 PPL, seqlen 2048, W4A4, MSE activations)

Run before the 8B jobs as a cheap pipeline check (`impl/sanity_ppl.sh`, logs in
`logs/sanity_compiled/`; BF16 = 20.97). Lower is better.

| Format | RTN | ScaleSearch | GPTQ | MSE + rec. | **SoScale** | SoScale-cw (not in paper) |
|---|---|---|---|---|---|---|
| MXFP4 | 32.92 | 33.01 | 28.21 | 28.70 | 28.72 | **27.72** |
| NVFP4 | 25.75 | 25.48 | 24.22 | 23.85 | 23.45 | **23.41** |
| HiF4 | 25.69 | 25.33 | 24.19 | **22.84** | **22.84** | 23.43 |

Local MSE search barely moves PPL relative to RTN, and makes it worse under MXFP4. That matches
the paper's Fig. 1c claim. Hessian scoring plus recovery gives the large gains. "SoScale-cw" is an
alternative reading of the recovery step (Hessian code search when a block is entered, then GPTQ's
column-wise recovery *inside* the block). Algorithm 1 has no intra-block compensation, so all
8B/14B rows use the literal paper variant. The probe shows that intra-block compensation helps
MXFP4 (32-element blocks, power-of-two scales only) but not HiF4. That may be why literal SoScale
only ties GPTQ under MXFP4 in the paper.

### Deviations and caveats

- **Simulated inference (fake quant).** Payload x scale values are stored in BF16 and multiplied
  with a BF16 GEMM (fp32 accumulation). The integer part is bf16-exact for all three formats. The
  NVFP4 FP32 tensor/token scales are applied to the GEMM output, as an NVFP4 kernel epilogue would
  do. No FP4 kernel is involved, so there is no kernel-coupling risk (verify-fromscratch-fidelity
  Part B does not apply; Part A checks are listed in `setup_patches/scaffold_0.txt`).
- **The activation quantizer is `torch.compile`d** (eager was ~10x slower on GSM8K decode).
  Inductor approximates `exp2` and drops `.to(bf16)` round trips, so both were replaced with
  bit-exact integer constructions. Compiled and eager outputs still differ on ~5e-6 of elements
  (rounding/search ties) with identical MSE. The Qwen3-0.6B sweep agrees between eager
  (`logs/sanity/`) and compiled (`logs/sanity_compiled/`) to within 0.1 PPL.
- **Cholesky precision changed mid-run.** One block-Hadamard HiF4 job hit a non-positive-definite
  rotated Hessian in fp32. The factorization then moved to fp64 with a GPTQ-style 10x damping
  fallback (commit de91975). Weights quantized before that change used the fp32 factor: 8B
  mxfp4-{soscale, soscale-had, gptq}, nvfp4-{soscale, soscale-had} and hif4-{soscale,
  soscale-had}; the "-w" rows reuse those weights. mxfp4-mserec started at the switch and most
  likely used fp64. It is the same algorithm; only round-off differs.
- **Re-runs.** The first attempt of `qwen3-8b-nvfp4-soscale-had` ran out of memory in the GSM8K
  prefill (fixed by row-chunking the activation search). The first attempt of
  `qwen3-8b-hif4-soscale-had` hit the fp32 Cholesky failure. Both were re-run from cached
  weights: the NVFP4 weights had been saved by the first attempt before it ran out of memory, and
  the HiF4 weights came from the `-w` twin, which quantized the same layers successfully.
- **Shared GPUs.** Jobs ran only on GPUs 4 and 6 of the 8x MI300X node, which were idle (0 %,
  ~0.3 GB, no processes) at launch. Small CI `pytest` processes from another user appeared on both
  later. Our processes cap their allocator at 45 % of VRAM (`SOSCALE_MEM_FRAC`) to leave room.
- **GSM8K filter (changed after the first results).** lm-eval reports strict-match and
  flexible-extract, and every `stdout.log` prints both. The first runs averaged with
  flexible-extract, because it was marginally closer on 8B BF16 (0.8795 vs paper 0.8810; strict
  0.8757). Qwen3-14B settled it in favour of **strict-match**: 14B BF16 strict = 0.8840 vs paper
  0.8863, while flexible = 0.8279. Flexible-extract takes the *last* number of the generation, and
  14B keeps generating after the `#### answer` line, which also explains the paper-vs-ours GSM8K
  gaps we first saw on 14B quantized rows (e.g. MXFP4 SoScale w/ Had.: strict 0.8666 vs paper
  0.8658, flexible 0.7316). The graded metric is therefore `avg_acc_strict`. For runs that
  finished before the switch, `impl/rescore.py` derives it from the raw per-task lines and
  appends it to the log under a marker. The original flexible-extract average stays in each log as
  `avg_acc:` / `avg_acc_flexible:`. On 8B the switch moves Avg. by <= 0.11, except NVFP4
  BlockRotation (70.70 -> 71.59; flexible-extract mis-parsed its GSM8K generations).


## Resources (per config)
| model | config | time | peak VRAM |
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



## Per-task raw scores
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


## Replay script (per config)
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
