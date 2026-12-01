"""Per-linear-layer weight quantizers: RTN, ScaleSearch, GPTQ, SoScale (+ ablations).

Notation follows the paper (Sec. Methodology, Algorithm 1):
  W (m x n), calibration Hessian H = X^T X (n x n), FP4 block Q of B input columns,
  future columns F, U upper-triangular with U^T U = (H + lambda I)^{-1}.

SoScale (Alg. 1), per block Q in input order:
  c*_Q  = argmin_{c in C_Q}  sum_i e_i(c)^T H_QQ e_i(c),   e_i(c) = W~_iQ - Q_F(W~_iQ; c)
  W^_Q  = Q_F(W~_Q; c*_Q);   E_Q = W~_Q - W^_Q
  W~_F <- W~_F - E_Q U_QQ^{-1} U_QF
'MSE + recovery' ablation (Table 3) = the same loop with H_QQ replaced by I.
ScaleSearch = MSE search, no recovery.  RTN = default codes, no recovery.
GPTQ = standard column-wise GPTQ (Frantar et al.) with the format's default scale codes
computed from the (compensated) weights when a block is entered, like GPTQ's groupwise
mode; error propagated per column.

All quantizers return (W_int, g): the dequantized weight is W_int * g, where g is the
NVFP4 FP32 tensor scale (None for MXFP4/HiF4). The tensor scale is computed ONCE from
the input W and kept fixed ("keeping the FP32 tensor scale fixed").
"""
from __future__ import annotations

import math
import sys

import torch

from formats import Format, mse_search_codes


# ----------------------------------------------------------------------------- utils
def hadamard(r: int, device=None) -> torch.Tensor:
    """Normalized Sylvester Hadamard matrix of size r (power of 2); orthogonal, symmetric."""
    assert r & (r - 1) == 0, r
    h = torch.ones(1, 1)
    while h.shape[0] < r:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(r)).to(device=device, dtype=torch.float32)


def block_rotate_last(x: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    """x @ R with R = blockdiag(hr, ..., hr) along the last dim."""
    r = hr.shape[0]
    *lead, k = x.shape
    return (x.reshape(*lead, k // r, r) @ hr.to(x.dtype)).reshape(*lead, k)


def rotate_hessian(H: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
    """R^T H R for block-diagonal R (hr symmetric); fp64 + symmetrized (fp32 round-off made
    a rotated 8B down_proj Hessian fail Cholesky)."""
    Hd = H.double()
    h = hr.double()
    Hr = block_rotate_last(Hd, h)          # H R
    Hr = block_rotate_last(Hr.T, h).T      # R^T (H R)   (R^T = R for symmetric hr blocks)
    return (0.5 * (Hr + Hr.T)).to(H.dtype)


def _prep_hessian(W: torch.Tensor, H: torch.Tensor, percdamp: float):
    """GPTQ preprocessing: dead columns, damping, upper Cholesky factor of H^{-1}.
    Cholesky in fp64 on the symmetrized H; if it still fails, the damping is raised 10x
    (up to 3 times) -- the usual GPTQ fallback; logged to stderr when it triggers."""
    H = 0.5 * (H + H.T)
    W = W.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    idx = torch.arange(H.shape[0], device=H.device)
    pd = percdamp
    for attempt in range(4):
        Hd = H.double().clone()
        Hd[idx, idx] += pd * torch.mean(torch.diag(Hd))
        L, info = torch.linalg.cholesky_ex(Hd)
        if int(info) == 0:
            Hinv = torch.cholesky_inverse(L)
            U, info2 = torch.linalg.cholesky_ex(Hinv, upper=True)   # U^T U = (H + lambda I)^{-1}
            if int(info2) == 0:
                break
        print(f"[soscale] Cholesky failed at percdamp={pd:g}; retrying with {pd * 10:g}",
              file=sys.stderr, flush=True)
        pd *= 10
    else:
        raise RuntimeError("Hessian not positive definite even with percdamp=10")
    return W, H, U.to(W.dtype)


def _select(fmt: Format, wq: torch.Tensor, g, Hb: torch.Tensor | None):
    """Search the per-row code for one block slice wq (m x B).
    Hb=None -> element-wise MSE score; else Hessian score e^T Hb e."""
    xb = wq.unsqueeze(1)                      # (m, 1, B): one block per row
    c0 = fmt.default_codes(xb, g)             # (m, 1)
    cands = fmt.candidates(c0)                # (K, m, 1)
    best_l = best_c = best_q = None
    for k in range(cands.shape[0]):
        ck = cands[k]
        q = fmt.dequant(xb, ck, g).squeeze(1)    # (m, B)
        e = wq - q
        l = (e * e).sum(-1) if Hb is None else ((e @ Hb) * e).sum(-1)
        if best_l is None:
            best_l, best_c, best_q = l, ck.clone(), q
        else:
            bt = l < best_l
            best_l = torch.where(bt, l, best_l)
            best_c = torch.where(bt.unsqueeze(-1), ck, best_c)
            best_q = torch.where(bt.unsqueeze(-1), q, best_q)
    return best_c.squeeze(-1), best_q


# ------------------------------------------------------------------------ quantizers
@torch.no_grad()
def quant_rtn(fmt: Format, W: torch.Tensor, H=None, **_):
    W = W.float()
    g = fmt.global_scale(W)
    xb = fmt.blocks(W)
    codes = fmt.default_codes(xb, g)
    return fmt.dequant_int(xb, codes, g).reshape(W.shape), g


@torch.no_grad()
def quant_scalesearch(fmt: Format, W: torch.Tensor, H=None, **_):
    W = W.float()
    g = fmt.global_scale(W)
    xb = fmt.blocks(W)
    codes = mse_search_codes(fmt, xb, g)
    return fmt.dequant_int(xb, codes, g).reshape(W.shape), g


@torch.no_grad()
def quant_soscale(fmt: Format, W: torch.Tensor, H: torch.Tensor, percdamp: float = 0.01,
                  hessian_score: bool = True, recovery: bool = True, lazy: int = 128,
                  return_loss: bool = False):
    """Algorithm 1. hessian_score=False -> 'MSE + recovery' ablation;
    recovery=False -> 'SoScale w/o rec.' (search only, on the original weights)."""
    W0 = W.float()
    g = fmt.global_scale(W0)                  # FP32 tensor scale: fixed, from original W
    m, n = W0.shape
    B = fmt.B
    assert n % B == 0 and lazy % B == 0
    W, Hs, U = _prep_hessian(W0, H.float(), percdamp)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, lazy):
        i2 = min(i1 + lazy, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        for j in range(0, i2 - i1, B):
            a, b = i1 + j, i1 + j + B
            wq = W1[:, j:j + B]
            Hb = Hs[a:b, a:b] if hessian_score else None
            c, q = _select(fmt, wq, g, Hb)
            Q[:, a:b] = fmt.dequant_int(wq.unsqueeze(1), c.unsqueeze(-1), g).squeeze(1)
            if not recovery:
                continue
            E = wq - q
            # Et = E U_QQ^{-1}  (solve Et U_QQ = E, U_QQ upper triangular)
            Et = torch.linalg.solve_triangular(U[a:b, a:b], E, upper=True, left=False)
            W1[:, j + B:] -= Et @ U[a:b, b:i2]
            Err1[:, j:j + B] = Et
        if recovery:
            W[:, i2:] -= Err1 @ U[i1:i2, i2:]
    # Q holds the bf16-exact "int" part (W^ = Q * g for NVFP4, W^ = Q otherwise)
    if return_loss:
        return Q, g, layer_loss(W0, Q if g is None else Q * g, Hs)
    return Q, g


@torch.no_grad()
def quant_gptq(fmt: Format, W: torch.Tensor, H: torch.Tensor, percdamp: float = 0.01,
               lazy: int = 128, code_rule: str = "default", **_):
    """Column-wise GPTQ; scale codes fixed per block when it is entered.
    code_rule='default' -> max-abs default codes (the GPTQ baseline).
    code_rule='hessian' -> NOT in the paper: SoScale's Hessian-scored code choice at block
    entry, then GPTQ's column-wise recovery inside the block (an alternative reading used
    only for the ambiguity analysis)."""
    W0 = W.float()
    g = fmt.global_scale(W0)
    m, n = W0.shape
    B = fmt.B
    W, Hs, U = _prep_hessian(W0, H.float(), percdamp)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, lazy):
        i2 = min(i1 + lazy, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        qmul = dsc = None
        for j in range(i2 - i1):
            if j % B == 0:
                blk = W1[:, j:j + B].unsqueeze(1)                 # (m, 1, B)
                if code_rule == "hessian":
                    a = i1 + j
                    codes, _ = _select(fmt, W1[:, j:j + B], g, Hs[a:a + B, a:a + B])
                    codes = codes.unsqueeze(-1)
                else:
                    codes = fmt.default_codes(blk, g)
                qm, ds = fmt.elem_scales(blk, codes, g)
                qmul, dsc = qm.squeeze(1), ds.squeeze(1)          # (m, B)
                isc = fmt.int_scale(blk, codes, g).squeeze(1)     # (m, B), no tensor scale
            w = W1[:, j]
            jj = j % B
            p = fmt.round_payload(w * qmul[:, jj])
            q = p * dsc[:, jj]
            Q[:, i1 + j] = p * isc[:, jj]
            err = (w - q) / U1[j, j]
            W1[:, j + 1:] -= err.unsqueeze(1) @ U1[j, j + 1:].unsqueeze(0)
            Err1[:, j] = err
        W[:, i2:] -= Err1 @ U[i1:i2, i2:]
    return Q, g


def layer_loss(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor) -> float:
    """tr((W - Wq) H (W - Wq)^T) = ||X W^T - X Wq^T||_F^2."""
    E = (W.float() - Wq.float())
    return float(((E @ H.float()) * E).sum())


METHODS = {
    "rtn": quant_rtn,
    "scalesearch": quant_scalesearch,
    "gptq": quant_gptq,
    "soscale": quant_soscale,
    "mse_rec": lambda fmt, W, H, **kw: quant_soscale(fmt, W, H, hessian_score=False, **kw),
    "soscale_norec": lambda fmt, W, H, **kw: quant_soscale(fmt, W, H, recovery=False, **kw),
    # not in the paper (ambiguity analysis only): Hessian code search + column-wise GPTQ
    "soscale_cw": lambda fmt, W, H, **kw: quant_gptq(fmt, W, H, code_rule="hessian", **kw),
}
NEEDS_HESSIAN = {"gptq", "soscale", "mse_rec", "soscale_norec", "soscale_cw"}
