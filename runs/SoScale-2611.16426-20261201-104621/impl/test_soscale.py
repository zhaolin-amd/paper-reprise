"""Algorithm checks for SoScale / GPTQ against closed forms and degenerate cases."""
import torch

from formats import HiF4, MXFP4, NVFP4
from soscale import (_prep_hessian, block_rotate_last, hadamard, layer_loss, quant_gptq,
                     quant_rtn, quant_scalesearch, quant_soscale, rotate_hessian)

torch.manual_seed(0)
FMTS = (MXFP4(), NVFP4(), HiF4())


def _deq(wi, g):
    return wi if g is None else wi * g


def _data(m=48, n=256, T=2048, corr=True):
    X = torch.randn(T, n, dtype=torch.float64)
    if corr:
        X = X @ (torch.eye(n, dtype=torch.float64) + 0.3 * torch.randn(n, n, dtype=torch.float64) / n ** 0.5)
        X[:, ::17] *= 6.0   # outlier channels
    W = torch.randn(m, n, dtype=torch.float64) * 0.05
    W[:, 5] *= 10
    return W.float(), (X.T @ X).float(), X.float()


def test_identity_hessian_collapses_to_scalesearch():
    """H = I: U is diagonal (U_QF = 0) so recovery is a no-op and the Hessian score is
    the MSE -> SoScale must equal ScaleSearch EXACTLY."""
    for f in FMTS:
        W, _, _ = _data()
        H = torch.eye(W.shape[1])
        a = _deq(*quant_soscale(f, W, H))
        b = _deq(*quant_scalesearch(f, W))
        assert torch.allclose(a, b, rtol=1e-6, atol=0), f.name  # nvfp4: (q*sb)*g vs q*(sb*g)


def test_no_recovery_identity_score_is_scalesearch():
    for f in FMTS:
        W, H, _ = _data()
        a = _deq(*quant_soscale(f, W, H, hessian_score=False, recovery=False))
        b = _deq(*quant_scalesearch(f, W))
        assert torch.allclose(a, b, rtol=1e-6, atol=0), f.name  # nvfp4: (q*sb)*g vs q*(sb*g)


def test_first_block_update_is_obs_optimum():
    """After committing block Q (the first B columns) with error E, the update to the
    remaining columns must be the least-squares optimum  dF = -E H_QF H_FF^{-1}
    (with the damped H), i.e. the paper's  -E U_QQ^{-1} U_QF."""
    f = MXFP4()
    W, H, _ = _data(n=128)
    B = f.B
    W2, Hs, U = _prep_hessian(W.double(), H.double(), 0.01)
    lam = 0.01 * torch.mean(torch.diag(Hs))
    Hd = Hs + lam * torch.eye(Hs.shape[0], dtype=Hs.dtype)
    E = torch.randn(W.shape[0], B, dtype=torch.float64)
    upd = -torch.linalg.solve_triangular(U[:B, :B], E, upper=True, left=False) @ U[:B, B:]
    ref = E @ Hd[:B, B:] @ torch.linalg.inv(Hd[B:, B:])   # = -E U_QQ^-1 U_QF
    assert torch.allclose(upd, ref, atol=1e-8, rtol=1e-6)


def test_lazy_batching_invariance():
    for f in FMTS:
        W, H, _ = _data()
        a = _deq(*quant_soscale(f, W.double(), H.double(), lazy=f.B))
        b = _deq(*quant_soscale(f, W.double(), H.double(), lazy=128))
        assert (a != b).float().mean() < 1e-3, f.name   # only fp-rounding-tie flips


def test_soscale_reduces_layer_loss():
    """Hessian-aware search + recovery should give lower ||XW^T - XWq^T||^2 than RTN and
    ScaleSearch, and recovery-without-Hessian-score should sit in between-ish."""
    for f in FMTS:
        W, H, _ = _data()
        L = {}
        L["rtn"] = layer_loss(W, _deq(*quant_rtn(f, W)), H)
        L["ss"] = layer_loss(W, _deq(*quant_scalesearch(f, W)), H)
        L["gptq"] = layer_loss(W, _deq(*quant_gptq(f, W, H)), H)
        L["so"] = layer_loss(W, _deq(*quant_soscale(f, W, H)), H)
        # (ss < rtn is NOT asserted: local MSE need not lower the layer loss -- paper Fig. 1c)
        assert L["so"] < min(L["ss"], L["rtn"], L["gptq"]), (f.name, L)
        # Search-only with the Hessian score minimizes the BLOCK-DIAGONAL surrogate
        # sum_b e_b^T H_bb e_b exactly (per row-block argmin) -> never worse than MSE there.
        Hbd = torch.zeros_like(H)
        for a in range(0, H.shape[0], f.B):
            Hbd[a:a + f.B, a:a + f.B] = H[a:a + f.B, a:a + f.B]
        l_norec = layer_loss(W, _deq(*quant_soscale(f, W, H, recovery=False)), Hbd)
        l_ss = layer_loss(W, _deq(*quant_scalesearch(f, W)), Hbd)
        assert l_norec <= l_ss * (1 + 1e-5), (f.name, l_norec, l_ss)
        assert L["gptq"] < L["rtn"], (f.name, L)


def test_gptq_degenerate_identity_is_rtn():
    """GPTQ with H = I has no cross-column coupling -> equals RTN."""
    for f in FMTS:
        W, _, _ = _data()
        a = _deq(*quant_gptq(f, W, torch.eye(W.shape[1])))
        b = _deq(*quant_rtn(f, W))
        assert torch.allclose(a, b, rtol=1e-6, atol=0), f.name  # nvfp4: (q*sb)*g vs q*(sb*g)


def test_hadamard_rotation_preserves_layer():
    W, H, X = _data(n=128)
    hr = hadamard(32)
    assert torch.allclose(hr @ hr.T, torch.eye(32), atol=1e-6)
    Wr = block_rotate_last(W, hr)
    Xr = block_rotate_last(X, hr)
    assert torch.allclose(Xr @ Wr.T, X @ W.T, atol=1e-3, rtol=1e-4)
    Hr = rotate_hessian(H.double(), hr.double())
    assert torch.allclose(Hr, (Xr.T @ Xr).double(), rtol=1e-3, atol=1e-1)


def test_int_weights_bf16_exact():
    """Returned W_int (W^ = W_int * g) must be exactly representable in bf16 so the eval
    model stores the quantized weights losslessly."""
    for f in FMTS:
        W, H, _ = _data()
        for wi, g in (quant_rtn(f, W), quant_scalesearch(f, W), quant_gptq(f, W, H),
                      quant_soscale(f, W, H)):
            assert torch.equal(wi.to(torch.bfloat16).float(), wi), f.name
