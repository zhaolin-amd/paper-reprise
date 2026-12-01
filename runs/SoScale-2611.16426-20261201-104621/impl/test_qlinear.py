"""QLinear (eval-time W4A4 layer) checks: row-chunking invariance and Hadamard exactness."""
import os

os.environ["SOSCALE_COMPILE"] = "0"
import torch  # noqa: E402

import qmodel  # noqa: E402
from formats import fake_quant, make_format  # noqa: E402
from soscale import block_rotate_last, hadamard, quant_rtn  # noqa: E402


def _layer(fmt_name, had, act="mse"):
    torch.manual_seed(0)
    f = make_format(fmt_name)
    W = torch.randn(96, 256) * 0.05
    hr = hadamard(f.B) if had else None
    Wr = block_rotate_last(W, hr) if had else W
    wi, g = quant_rtn(f, Wr)
    return f, qmodel.QLinear(wi, g, None, f, act, hr), wi, g, hr


def test_chunking_invariant():
    for name in ("mxfp4", "nvfp4", "hif4"):
        f, ql, *_ = _layer(name, had=True)
        x = torch.randn(3, 50, 256, dtype=torch.bfloat16)
        qmodel.ACT_CHUNK_ROWS = 7
        a = ql(x)
        qmodel.ACT_CHUNK_ROWS = 8192
        b = ql(x)
        assert torch.equal(a, b), name


def test_matches_reference_w4a4():
    """y == Q_act(x R) @ (W_int g_w)^T computed independently in fp32 (up to bf16 output)."""
    for name in ("mxfp4", "nvfp4", "hif4"):
        for had in (False, True):
            f, ql, wi, g, hr = _layer(name, had)
            x = torch.randn(4, 9, 256, dtype=torch.bfloat16)
            xr = block_rotate_last(x.float(), hr) if had else x.float()
            xi, gx = fake_quant(f, xr, "mse", per_row_global=True)
            xd = xi if gx is None else xi * gx
            wd = wi if g is None else wi * g
            ref = xd @ wd.T
            out = ql(x).float()
            assert torch.allclose(out, ref, rtol=1e-2, atol=1e-3), (name, had)
