"""Regenerate the SoScale algorithm-overview diagram for the report.

SoScale (arXiv 2611.16426) quantizes each linear layer's weights to a hierarchical FP4
format (MXFP4 / NVFP4 / HiF4) block by block. For every FP4 block Q of B input columns it
(2.1) tries a small window of LEGAL scale codes around the default max-abs code and keeps,
per output row, the one with the smallest Hessian-weighted error e^T H_QQ e, then
(2.2) commits the block and propagates its error to the not-yet-quantized columns with the
GPTQ back-substitution  W_F <- W_F - E_Q U_QQ^{-1} U_QF, so later searches run on
compensated weights. Activations use an online per-token MSE scale rule.

Output: figures/soscale_overview.png (embedded via analysis_en.md / analysis_zh.md).
Run:  env/bin/python figures/gen_soscale_diagram.py   (needs matplotlib)
"""
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "cm"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(__file__), "soscale_overview.png")

fig, ax = plt.subplots(figsize=(12.6, 11.2))
ax.set_xlim(0, 12.6)
ax.set_ylim(0, 11.2)
ax.axis("off")
fig.patch.set_facecolor("white")


def rbox(cx, cy, w, h, fc, ec, lw=1.8):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.12",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))


def t(x, y, s, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("zorder", 3)
    ax.text(x, y, s, **kw)


def arr(x0, y0, x1, y1, color="#7a7a7a", lw=2.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=15,
                                shrinkA=0, shrinkB=0), zorder=4)


CX = 5.4
W = 9.6

# 1. calibration
rbox(CX, 10.35, W, 1.0, "#EAF4EA", "#3C8D3C")
t(CX, 10.6, "1. Calibration (per linear layer, GPTQ-style sequential pass)",
  fontsize=11.5, weight="bold", color="#245a24")
t(CX, 10.12, r"$H = X^\top X$  (128 x 2048 WikiText-2 tokens);   optional block Hadamard (w/ Had.):"
  r"  $W\!\leftarrow\!WR,\ H\!\leftarrow\!R^\top H R$", fontsize=10.3)

arr(CX, 9.7, CX, 9.28)

# factor
rbox(CX, 8.8, W, 0.72, "#EAF4EA", "#3C8D3C")
t(CX, 8.8, r"$U^\top U = (H + \lambda I)^{-1}$   (upper Cholesky,  $\lambda = 0.01\,\overline{\mathrm{diag}(H)}$);"
  r"   $\widetilde W \leftarrow W$", fontsize=10.5)

arr(CX, 8.32, CX, 7.9)

# 2.1 search
rbox(CX, 7.0, W, 1.55, "#EBF2FB", "#2E6DB4")
t(CX, 7.52, r"2.1  Hessian-aware scale-code search  (FP4 block $Q$, next $B$ columns)",
  fontsize=11.5, weight="bold", color="#1d4b80")
t(CX, 7.02, r"candidates  $\mathcal{C}_Q = \{c_0 + f\}$, $f$ in a small window, clipped to legal codes"
  r"  ($c_0$ = default max-abs code)", fontsize=10.3)
t(CX, 6.55, r"$c^\star_{i,Q} = \arg\min_{c}\ e_i(c)^\top H_{QQ}\, e_i(c),\quad"
  r" e_i(c) = \widetilde w_{i,Q} - Q_{\mathcal{F}}(\widetilde w_{i,Q};c)$   (per row $i$)",
  fontsize=10.5)

arr(CX, 6.1, CX, 5.68)

# 2.2 recovery
rbox(CX, 4.95, W, 1.25, "#FDF1E4", "#C9771B")
t(CX, 5.3, "2.2  Commit block + second-order error recovery", fontsize=11.5,
  weight="bold", color="#8a4d0c")
t(CX, 4.8, r"$\widehat W_{:,Q} = Q_{\mathcal{F}}(\widetilde W_{:,Q}; c^\star_Q),\quad"
  r"E_Q = \widetilde W_{:,Q} - \widehat W_{:,Q},\quad"
  r"\widetilde W_{:,F} \leftarrow \widetilde W_{:,F} - E_Q\,U_{QQ}^{-1} U_{QF}$", fontsize=10.5)

# loop-back lane on the right
LX = CX + W / 2 + 0.55
ax.plot([CX + W / 2 + 0.15, LX], [4.95, 4.95], color="#C9771B", lw=2.0, zorder=4)
ax.plot([LX, LX], [4.95, 7.0], color="#C9771B", lw=2.0, zorder=4)
arr(LX, 7.0, CX + W / 2 + 0.15, 7.0, color="#C9771B")
t(LX + 0.12, 5.97, "next block\n(compensated\nweights)", fontsize=9.2, color="#8a4d0c",
  ha="left")

arr(CX, 4.2, CX, 3.78)

# formats
rbox(CX, 3.05, W, 1.25, "#F4F0FA", "#6A4C9C")
t(CX, 3.4, r"Legal scale codes searched, per format  ($Q_{\mathcal{F}}$ payload rounding unchanged)",
  fontsize=11, weight="bold", color="#45306b")
t(CX, 2.98, r"MXFP4: E8M0 $2^c$ per 32      |      NVFP4: E4M3 code per 16 (FP32 tensor scale fixed)",
  fontsize=10.0)
t(CX, 2.62, r"HiF4: E6M2 per 64, level-2/3 E1 micro-exponents re-derived from each candidate",
  fontsize=10.0)

arr(CX, 2.3, CX, 1.88)

# inference
rbox(CX, 1.2, W, 1.1, "#F2F2F2", "#666666")
t(CX, 1.48, "3. Inference (W4A4, no search on the weight path)", fontsize=11.5,
  weight="bold", color="#333333")
t(CX, 1.0, r"$\widehat Y = \widehat X\,\widehat W^\top$ with stored FP4 payload + $c^\star$;"
  r"   activations: per-token MSE block scale $D_{\mathcal{F}}$ (or direct RTN)",
  fontsize=10.0)

fig.savefig(OUT, dpi=160, bbox_inches="tight", pad_inches=0.25, facecolor="white")
print("wrote", OUT)
