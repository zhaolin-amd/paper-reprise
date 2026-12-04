"""Hierarchical FP4 formats used by SoScale (arXiv 2611.16426): MXFP4, NVFP4, HiF4.

Every format is expressed through ONE abstraction, mirroring the paper's notation
Q_F(w_b; c): a block of B input-dim elements, a legal *scale code* c per block, and a
quantizer that rounds/clips the payload given that code. SoScale / ScaleSearch only
change WHICH legal code each block uses; the payload rounding rule is fixed.

Interface (all tensors fp32; blocks along the LAST dim):
    fmt.B                                   block size along the contraction dim
    fmt.offsets                             candidate code offsets (search window)
    fmt.global_scale(x)                     tensor-level scale (NVFP4 FP32 scale), else None
    fmt.default_codes(xb, g)                default (max-abs) code per block, int64 (..., nb)
    fmt.clamp_codes(c)                      clip codes to the legal range
    fmt.elem_scales(xb, codes, g)           (qmul, dscale) per element, (..., nb, B)
    fmt.dequant(xb, codes, g)               round(xb*qmul) * dscale            (fake quant)
    fmt.dequant_int(xb, codes, g)           same, WITHOUT the tensor-level scale g

Formats (Table 1 of the paper):
  MXFP4 : E2M1 payload, E8M0 power-of-two scale per 32. Default = OCP rule
          e = floor(log2 amax) - 2 (emax of E2M1), codes e in [-127, 127].
  NVFP4 : E2M1 payload, E4M3 scale per 16, FP32 tensor scale s_t = amax_T/(6*448)
          (kept FIXED, paper Sec. Method). Default block code = E4M3(amax_b/(6 s_t))
          (RNE). Codes are the E4M3 bit patterns 1..126 (0 = zero, 127 = NaN);
          stepping the code by +-1 moves to the adjacent representable E4M3 value
          (ScaleSearch's reinterpret(int8)+f).
  HiF4  : S1P2 (=E1M2, magnitudes {0,.25,...,1.75}) payload; per-64 E6M2 scale
          (bias 48, 2-bit mantissa, normal only), per-8 and per-4 1-bit micro-exponents.
          Default follows Algorithm 1 of the HiF4 paper (arXiv 2602.11287):
          SF = Vmax * bf16(1/7) -> E6M2 (RNE); REC = bf16(1/E6M2);
          E1_8 = [V8*REC >= 4]; E1_16 = [V16*REC*2^-E1_8 >= 2];
          payload = S1P2(V*REC*2^-(E1_8+E1_16)); value = E6M2*2^(E1_8+E1_16)*S1P2.
          SoScale searches the E6M2 code; the E1 bits are re-derived from the
          candidate ("derives the E1 scales accordingly").
"""
from __future__ import annotations

import torch

_TINY = 1e-30


_DEV_CACHE: dict = {}


def on_device(t: torch.Tensor, device, dtype=None) -> torch.Tensor:
    """Cached per-device copy of a constant table (avoids a blocking host->device copy
    on every call, which dominated the decode step)."""
    key = (id(t), str(device), dtype)
    if key not in _DEV_CACHE:
        _DEV_CACHE[key] = t.to(device=device, dtype=dtype or t.dtype)
    return _DEV_CACHE[key]


def pow2(e: torch.Tensor) -> torch.Tensor:
    """Exact 2^e (fp32) for integer-valued e in [-126, 127], built from the exponent bits.
    (torch.exp2 may lower to an approximate exp2 under torch.compile / fast-math.)"""
    e = e.to(torch.int32).clamp(-126, 127)
    return ((e + 127) << 23).view(torch.float32)

# ----------------------------------------------------------------------------- E2M1
E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_MAX = 6.0


def round_e2m1(v: torch.Tensor) -> torch.Tensor:
    """Round to nearest E2M1 value, ties to even code (even mantissa), clamp to +-6."""
    lv = on_device(E2M1_LEVELS, v.device, v.dtype)
    a = v.abs().clamp_max(E2M1_MAX)
    lo_idx = (torch.bucketize(a, lv, right=True) - 1).clamp(0, 6)
    lo = lv[lo_idx]
    hi = lv[lo_idx + 1]
    dlo = a - lo
    dhi = hi - a
    pick_hi = (dhi < dlo) | ((dhi == dlo) & (lo_idx % 2 == 1))  # tie -> even index
    q = torch.where(pick_hi, hi, lo)
    return torch.copysign(q, v)


# ----------------------------------------------------------------------------- S1P2
S1P2_MAX = 1.75


def round_s1p2(v: torch.Tensor) -> torch.Tensor:
    """Round to the S1P2 grid {0, .25, ..., 1.75} (RNE), clamp to +-1.75, keep sign."""
    q = torch.round(v.abs() * 4.0) / 4.0  # torch.round = half-to-even
    q = q.clamp_max(S1P2_MAX)
    return torch.copysign(q, v)


# ----------------------------------------------------------------------------- E4M3
def _e4m3_table() -> torch.Tensor:
    """Value of every E4M3 (fn) bit pattern 0..127 (positive half); 127 is NaN."""
    codes = torch.arange(0, 128, dtype=torch.uint8)
    return codes.view(torch.float8_e4m3fn).to(torch.float32)


E4M3_TABLE = _e4m3_table()
E4M3_MIN_CODE, E4M3_MAX_CODE = 1, 126   # 0 -> zero scale (illegal), 127 -> NaN


def e4m3_code(v: torch.Tensor) -> torch.Tensor:
    """RNE-cast positive fp32 -> E4M3 bit pattern (int64), saturating at 448."""
    v = v.clamp(0.0, 448.0)
    return v.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)


# ----------------------------------------------------------------------------- E6M2
E6M2_BIAS = 48
E6M2_MAX_CODE = 254   # 255 = NaN; 254 = 2^15 * 1.5
BF16_INV7 = float(torch.tensor(1.0 / 7.0, dtype=torch.bfloat16).float())


def e6m2_value(code: torch.Tensor) -> torch.Tensor:
    code = code.to(torch.int64)
    e = (code >> 2) - E6M2_BIAS
    m = code & 3
    return (1.0 + m.to(torch.float32) / 4.0) * pow2(e)


def e6m2_code(v: torch.Tensor) -> torch.Tensor:
    """Round positive fp32 to nearest E6M2 (RNE on the 2-bit mantissa), as a code."""
    v = v.clamp_min(2.0 ** -E6M2_BIAS)
    mant, ex = torch.frexp(v)               # v = mant * 2^ex, mant in [0.5, 1)
    e = ex.to(torch.int64) - 1              # v = (2*mant) * 2^e, 2*mant in [1, 2)
    frac = (2.0 * mant - 1.0) * 4.0         # in [0, 4)
    m = torch.round(frac).to(torch.int64)   # RNE
    carry = m == 4
    e = torch.where(carry, e + 1, e)
    m = torch.where(carry, torch.zeros_like(m), m)
    code = (e + E6M2_BIAS) * 4 + m
    return code.clamp(0, E6M2_MAX_CODE)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 -> bf16 (RNE) and back, via integer bit ops so torch.compile cannot
    elide it (inductor drops a .to(bf16).to(fp32) round trip). Finite inputs only."""
    b = x.to(torch.float32).contiguous().view(torch.int32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536   # -65536 == 0xFFFF0000 as int32
    return b.view(torch.float32)


# ============================================================================ formats
class Format:
    name: str = ""
    B: int = 0
    offsets: tuple = ()
    code_min: int = 0
    code_max: int = 0

    def global_scale(self, x: torch.Tensor, per_row: bool = False):
        return None

    def clamp_codes(self, c: torch.Tensor) -> torch.Tensor:
        return c.clamp(self.code_min, self.code_max)

    def blocks(self, x: torch.Tensor) -> torch.Tensor:
        *lead, k = x.shape
        assert k % self.B == 0, f"{self.name}: last dim {k} not divisible by {self.B}"
        return x.reshape(*lead, k // self.B, self.B)

    def round_payload(self, v: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def default_codes(self, xb, g=None):
        raise NotImplementedError

    def elem_scales(self, xb, codes, g=None):
        raise NotImplementedError

    def int_scale(self, xb, codes, g=None):
        """Per-element dequant scale WITHOUT the tensor-level scale g (only NVFP4 has
        one): dscale == int_scale * g. For MX/HiF4 this is just dscale."""
        return self.elem_scales(xb, codes, g)[1]

    def dequant_int(self, xb, codes, g=None):
        """Fake-quant without g: returns v with xb ~= v * g; v is bf16-exact."""
        qmul, _ = self.elem_scales(xb, codes, g)
        return self.round_payload(xb * qmul) * self.int_scale(xb, codes, g)

    def dequant(self, xb, codes, g=None):
        qmul, dscale = self.elem_scales(xb, codes, g)
        return self.round_payload(xb * qmul) * dscale

    def candidates(self, c0: torch.Tensor) -> torch.Tensor:
        """(K, *c0.shape) candidate codes: default + offsets, clipped to legal range."""
        offs = on_device(self._offs, c0.device)
        shape = (len(self.offsets),) + (1,) * c0.dim()
        return self.clamp_codes(c0.unsqueeze(0) + offs.view(shape))


class MXFP4(Format):
    name, B = "mxfp4", 32
    code_min, code_max = -127, 127

    def __init__(self, offsets=(-2, -1, 0, 1, 2)):
        self.offsets = tuple(offsets)
        self._offs = torch.tensor(self.offsets, dtype=torch.int64)

    def round_payload(self, v):
        return round_e2m1(v)

    def default_codes(self, xb, g=None):
        amax = xb.abs().amax(-1).clamp_min(_TINY)
        _m, ex = torch.frexp(amax)                  # floor(log2 amax) = ex - 1
        return self.clamp_codes(ex.to(torch.int64) - 1 - 2)   # OCP: minus emax(E2M1)=2

    def elem_scales(self, xb, codes, g=None):
        s = pow2(codes).unsqueeze(-1)
        return (1.0 / s).expand_as(xb), s.expand_as(xb)


class NVFP4(Format):
    name, B = "nvfp4", 16
    code_min, code_max = E4M3_MIN_CODE, E4M3_MAX_CODE

    def __init__(self, offsets=(-2, -1, 0, 1, 2, 3, 4, 5, 6)):
        self.offsets = tuple(offsets)
        self._offs = torch.tensor(self.offsets, dtype=torch.int64)

    def round_payload(self, v):
        return round_e2m1(v)

    def global_scale(self, x, per_row: bool = False):
        """FP32 tensor scale amax/(6*448). per_row=True -> one per row (used for the
        per-token dynamic activation rule). Shape: scalar-like (1,)*dim or (..., 1)."""
        if per_row:
            amax = x.abs().amax(-1, keepdim=True)
        else:
            amax = x.abs().amax().reshape((1,) * (x.dim() - 1) + (1,))
        return (amax / (E2M1_MAX * 448.0)).clamp_min(_TINY).to(torch.float32)

    def default_codes(self, xb, g=None):
        amax = xb.abs().amax(-1)                          # (..., nb)
        c = e4m3_code(amax / (E2M1_MAX * g))              # g broadcasts over nb
        return self.clamp_codes(c)

    def elem_scales(self, xb, codes, g=None):
        tab = on_device(E4M3_TABLE, xb.device)
        sb = tab[codes]                                    # (..., nb)
        s = (sb * g).unsqueeze(-1)                         # (..., nb, 1)
        return (1.0 / s).expand_as(xb), s.expand_as(xb)

    def int_scale(self, xb, codes, g=None):
        """E4M3 block scale only; the FP32 tensor scale g is applied separately (as in
        an NVFP4 GEMM epilogue), so payload * int_scale is exact in bf16."""
        return on_device(E4M3_TABLE, xb.device)[codes].unsqueeze(-1).expand_as(xb)


class HiF4(Format):
    name, B = "hif4", 64
    code_min, code_max = 0, E6M2_MAX_CODE

    def __init__(self, offsets=(-2, -1, 0, 1, 2, 3, 4)):
        self.offsets = tuple(offsets)
        self._offs = torch.tensor(self.offsets, dtype=torch.int64)

    def round_payload(self, v):
        return round_s1p2(v)

    def default_codes(self, xb, g=None):
        vmax = xb.abs().amax(-1)
        sf = vmax * BF16_INV7
        return e6m2_code(sf)

    def elem_scales(self, xb, codes, g=None):
        val = e6m2_value(codes)                            # (..., nb)
        rec = _bf16(1.0 / val)                             # E6M2_REC_to_BF16 (exact LUT recip -> bf16)
        a = xb.abs()
        *lead, nb, B = xb.shape
        v16 = a.reshape(*lead, nb, 16, 4).amax(-1)         # (..., nb, 16)
        v8 = v16.reshape(*lead, nb, 8, 2).amax(-1)         # (..., nb, 8)
        r = rec.unsqueeze(-1)
        e1_8 = (v8 * r >= 4.0).to(torch.float32)           # (..., nb, 8)
        e1_8_16 = e1_8.repeat_interleave(2, dim=-1)        # (..., nb, 16)
        e1_16 = (v16 * r * pow2(-e1_8_16) >= 2.0).to(torch.float32)
        e = (e1_8_16 + e1_16).repeat_interleave(4, dim=-1)  # (..., nb, 64)
        qmul = r * pow2(-e)
        dscale = val.unsqueeze(-1) * pow2(e)
        return qmul, dscale


def make_format(name: str) -> Format:
    name = name.lower()
    if name == "mxfp4":
        return MXFP4()
    if name == "nvfp4":
        return NVFP4()
    if name == "hif4":
        return HiF4()
    raise ValueError(name)


# ============================================================================ search
@torch.no_grad()
def mse_search_codes(fmt: Format, xb: torch.Tensor, g=None) -> torch.Tensor:
    """ScaleSearch / D_F: per block, the candidate code minimizing the block's
    element-wise squared error. Loops over candidates (memory ~ 3x xb)."""
    c0 = fmt.default_codes(xb, g)
    cands = fmt.candidates(c0)
    best_c = c0.clone()
    best_l = None
    for k in range(cands.shape[0]):
        ck = cands[k]
        err = (xb - fmt.dequant(xb, ck, g)).pow(2).sum(-1)
        if best_l is None:
            best_l, best_c = err, ck.clone()
        else:
            better = err < best_l
            best_l = torch.where(better, err, best_l)
            best_c = torch.where(better, ck, best_c)
    return best_c


@torch.no_grad()
def fake_quant(fmt: Format, x: torch.Tensor, mode: str = "rtn", per_row_global: bool = False):
    """Fake-quantize x along its last dim. mode: 'rtn' (default codes) | 'mse' (search).
    Returns (x_int, g): x ~= x_int * g, where g is the NVFP4 tensor/row scale (or None).
    x_int is exactly representable in bf16 for all three formats."""
    xf = x.to(torch.float32)
    g = fmt.global_scale(xf, per_row=per_row_global)
    xb = fmt.blocks(xf)
    # g: (..., 1) aligned with x's rows; broadcasts against per-block codes (..., nb)
    codes = fmt.default_codes(xb, g) if mode == "rtn" else mse_search_codes(fmt, xb, g)
    xi = fmt.dequant_int(xb, codes, g).reshape(xf.shape)
    return xi, g
