"""Closed-form / spec checks for the FP4 format quantizers (independent of the paper's
reported numbers). Run: env/bin/python -m pytest impl/ -q"""
import itertools

import torch

from formats import (E2M1_LEVELS, E4M3_TABLE, HiF4, MXFP4, NVFP4, e6m2_code, e6m2_value,
                     fake_quant, mse_search_codes, round_e2m1, round_s1p2)

torch.manual_seed(0)


def test_e2m1_nearest_and_ties_to_even():
    lv = E2M1_LEVELS
    x = torch.linspace(-7, 7, 20001)
    q = round_e2m1(x)
    # every output is a level and is a nearest level
    d = (x.abs().clamp_max(6).unsqueeze(1) - lv.unsqueeze(0)).abs()
    assert torch.allclose((q.abs() - x.abs().clamp_max(6)).abs(), d.min(1).values)
    ties = {0.25: 0.0, 0.75: 1.0, 1.25: 1.0, 1.75: 2.0, 2.5: 2.0, 3.5: 4.0, 5.0: 4.0}
    for t, want in ties.items():
        assert round_e2m1(torch.tensor([t, -t])).tolist() == [want, -want]


def test_s1p2_grid():
    x = torch.tensor([0.1, 0.125, 0.375, 1.6, 1.8, 9.0, -0.3])
    assert round_s1p2(x).tolist() == [0.0, 0.0, 0.5, 1.5, 1.75, 1.75, -0.25]


def test_mxfp4_ocp_default_scale():
    f = MXFP4()
    # amax in [4*2^e, 8*2^e) -> scale 2^e, so scaled amax in [4, 8) (OCP rule)
    for amax in [0.3, 1.0, 4.0, 5.99, 6.0, 7.99, 8.0, 1e-3, 123.0]:
        xb = torch.zeros(1, 1, 32)
        xb[0, 0, 0] = amax
        c = f.default_codes(xb)
        s = 2.0 ** c.item()
        assert 4.0 <= amax / s < 8.0, (amax, s)


def test_mxfp4_exact_roundtrip():
    f = MXFP4()
    # values s * E2M1 with amax level 6 or 4 -> exactly representable at default code
    s = 2.0 ** -5
    lv = torch.cat([E2M1_LEVELS, -E2M1_LEVELS])
    x = (lv[torch.randint(0, 16, (8, 64))] * s)
    x[:, 0] = 4.0 * s
    x[:, 32] = 4.0 * s
    xi, g = fake_quant(f, x, "rtn")
    assert g is None and torch.equal(xi, x)


def test_e4m3_table_monotone_and_codes():
    t = E4M3_TABLE[:127]
    assert torch.all(t[1:] > t[:-1])
    assert t[126] == 448.0 and t[1] == 2.0 ** -9


def test_nvfp4_global_scale_and_int_split():
    f = NVFP4()
    x = torch.randn(16, 128) * 0.02
    xi, g = fake_quant(f, x, "rtn")
    full = f.dequant(f.blocks(x), f.default_codes(f.blocks(x), g), g).reshape(x.shape)
    assert torch.allclose(xi * g, full, rtol=1e-6, atol=0)
    # x_int = E4M3 * E2M1 products -> exactly representable in bf16
    assert torch.equal(xi.to(torch.bfloat16).float(), xi)
    # scaled block amax lands near 6 (E4M3 rounding of amax/6 has <= 1/16 rel. error)
    xb = f.blocks(x)
    c = f.default_codes(xb, g)
    sb = E4M3_TABLE[c] * g
    r = xb.abs().amax(-1) / sb
    assert torch.all((r > 6 * (1 - 1 / 15)) & (r < 6 * (1 + 1 / 15)))


def test_e6m2_codec():
    for code in [0, 1, 2, 3, 4, 100, 191, 192, 254]:
        v = e6m2_value(torch.tensor([code]))
        assert e6m2_code(v).item() == code
    assert e6m2_value(torch.tensor([192])).item() == 1.0       # 2^0 * 1.00
    assert e6m2_value(torch.tensor([254])).item() == 2 ** 15 * 1.5
    # RNE between 1.0 and 1.25: 1.125 -> 1.0 (even mantissa 0), 1.375 -> 1.5 (m=2 even)
    assert e6m2_value(e6m2_code(torch.tensor([1.125]))).item() == 1.0
    assert e6m2_value(e6m2_code(torch.tensor([1.375]))).item() == 1.5


def test_hif4_hand_example():
    """64-group with Vmax=7: SF=7*bf16(1/7)~0.998 -> E6M2 1.0; micro-exponents from
    thresholds 4 (per 8) and 2 (per 4)."""
    f = HiF4()
    x = torch.zeros(1, 1, 64)
    x[0, 0, 0] = 7.0       # group 8#0: V8=7>=4 -> E1_8=1; sub4#0: 7/2=3.5>=2 -> E1_16=1
    x[0, 0, 4] = 1.0       # same 8-group, sub4#1: 1/2 < 2 -> E1_16=0 -> scale 2
    x[0, 0, 8] = 3.0       # 8-group#1: 3<4 -> E1_8=0; sub4: 3>=2 -> E1_16=1 -> scale 2
    x[0, 0, 16] = 0.3      # scale 1 -> S1P2(0.3)=0.25
    c = f.default_codes(x)
    assert e6m2_value(c).item() == 1.0
    q = f.dequant(x, c)
    assert q[0, 0, 0].item() == 7.0
    assert q[0, 0, 4].item() == 1.0
    assert q[0, 0, 8].item() == 3.0
    assert q[0, 0, 16].item() == 0.25


def test_search_never_worse_than_default():
    for f in (MXFP4(), NVFP4(), HiF4()):
        x = torch.randn(64, 256) * torch.rand(64, 1)
        x[:, ::37] *= 8  # outliers
        g = f.global_scale(x)
        xb = f.blocks(x)
        e0 = (xb - f.dequant(xb, f.default_codes(xb, g), g)).pow(2).sum(-1)
        e1 = (xb - f.dequant(xb, mse_search_codes(f, xb, g), g)).pow(2).sum(-1)
        assert torch.all(e1 <= e0 + 1e-12)
        assert e1.sum() < e0.sum()


def test_candidates_legal():
    f = NVFP4()
    c = f.candidates(torch.tensor([1, 60, 126]))
    assert c.min() >= 1 and c.max() <= 126
    f = MXFP4()
    c = f.candidates(torch.tensor([-127, 0, 127]))
    assert c.min() >= -127 and c.max() <= 127


def test_bf16_bit_rounding_matches_torch():
    from formats import _bf16
    x = torch.randn(100000) * torch.exp2(torch.randint(-60, 60, (100000,)).float())
    x = torch.cat([x, torch.tensor([1.0 / 7, 0.8, 1 / 1.75, 1 / 1.25, 1 / 1.5])])
    assert torch.equal(_bf16(x), x.to(torch.bfloat16).float())
