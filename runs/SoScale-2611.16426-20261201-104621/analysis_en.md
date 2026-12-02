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
