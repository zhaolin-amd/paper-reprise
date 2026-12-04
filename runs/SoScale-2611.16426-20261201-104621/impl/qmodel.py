"""Apply a W4A4 hierarchical-FP4 method to a HF causal LM (Qwen3).

Paper setup (Sec. Experiments): quantize the linear layers inside transformer blocks
(q/k/v/o, gate/up/down); keep embeddings, LM head and norms in BF16. Weights use the
compared weight quantizer; activations use the online per-token rule:
  act='mse' -> D_F = per-token-block element-wise-MSE scale search (main Table 2)
  act='rtn' -> direct RTN default scale (Table 3 "-w" rows)
Calibration (GPTQ / SoScale / MSE+rec): 128 x 2048-token WikiText-2 train windows,
GPTQ-style sequential pass over decoder layers; within a layer the sub-groups are
quantized true-sequentially ([q,k,v] -> [o] -> [gate,up] -> [down]) and the inputs of
layer l+1 are produced by the already-quantized layer l (weights only; activations stay
full precision during calibration, as in GPTQ).
Block Hadamard ("w/ Had."): R = blockdiag(H_r) along the input dim with r = the format's
top-level block size (32/16/64); W <- W R, H <- R^T H R offline, x <- x R online.
"""
from __future__ import annotations

import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from formats import Format, fake_quant
from soscale import METHODS, NEEDS_HESSIAN, block_rotate_last, hadamard, rotate_hessian

SEQ_GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
              ["self_attn.o_proj"],
              ["mlp.gate_proj", "mlp.up_proj"],
              ["mlp.down_proj"]]


_ACT_FNS = {}
ACT_CHUNK_ROWS = int(os.environ.get("SOSCALE_ACT_CHUNK", "8192"))


def act_quant_fn(fmt: Format, mode: str):
    """Online per-token activation quantizer, torch.compile'd (eager is ~10-20x slower:
    dozens of tiny kernels per linear per decode step). Compile-safety: exact pow2 and
    bit-level bf16 rounding in formats.py; residual eager/compiled disagreement is ~5e-6
    of elements (rounding ties / MSE-search ties). SOSCALE_COMPILE=0 -> eager."""
    key = (fmt.name, mode)
    if key not in _ACT_FNS:
        fn = lambda x: fake_quant(fmt, x, mode, per_row_global=True)  # noqa: E731
        if os.environ.get("SOSCALE_COMPILE", "1") == "1":
            fn = torch.compile(fn, dynamic=True)
        _ACT_FNS[key] = fn
    return _ACT_FNS[key]


def log(*a):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *a, file=sys.stderr, flush=True)


class QLinear(nn.Module):
    """y = (Q_act(x R) * g_x) @ (W_int * g_w)^T  computed as  (x_int @ W_int^T) * (g_x g_w).
    x_int / W_int are exactly representable in bf16 for all three formats, so the bf16
    GEMM with fp32 accumulation is exact up to accumulation order."""

    def __init__(self, w_int: torch.Tensor, w_g, bias, fmt: Format, act: str | None,
                 hr: torch.Tensor | None):
        super().__init__()
        self.in_features = w_int.shape[1]
        self.out_features = w_int.shape[0]
        self.register_buffer("weight", w_int.to(torch.bfloat16), persistent=False)
        self.w_g = None if w_g is None else float(w_g.reshape(-1)[0])
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone(), requires_grad=False)
        self.fmt, self.act = fmt, act
        if hr is not None:
            self.register_buffer("hr", hr, persistent=False)
        else:
            self.hr = None

    def forward(self, x):
        dt = x.dtype
        if self.hr is not None:
            x = block_rotate_last(x.float(), self.hr)
        if self.act is None:
            y = F.linear(x.to(torch.bfloat16), self.weight)
            gx = None
        else:
            # per-token rule -> rows are independent; chunk rows to bound the fp32
            # temporaries of the candidate search (else long 5-shot prefills OOM)
            fn = act_quant_fn(self.fmt, self.act)
            xs = x.reshape(-1, x.shape[-1])
            ys, gs = [], []
            for c in torch.split(xs, ACT_CHUNK_ROWS):
                xi, g = fn(c)
                ys.append(F.linear(xi.to(torch.bfloat16), self.weight))
                gs.append(g)
            y = torch.cat(ys).reshape(*x.shape[:-1], -1)
            gx = None if gs[0] is None else torch.cat(gs).reshape(*x.shape[:-1], 1)
        if gx is not None or self.w_g is not None:
            s = (gx if gx is not None else 1.0) * (self.w_g if self.w_g is not None else 1.0)
            y = (y.float() * s)
        y = y.to(dt)
        if self.bias is not None:
            y = y + self.bias
        return y


def get_wikitext2_calib(tok, nsamples=128, seqlen=2048, seed=0):
    from datasets import load_dataset
    tr = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    enc = tok("\n\n".join(tr["text"]), return_tensors="pt").input_ids
    random.seed(seed)
    out = []
    for _ in range(nsamples):
        i = random.randint(0, enc.shape[1] - seqlen - 1)
        out.append(enc[:, i:i + seqlen])
    return torch.cat(out, 0)


def _linears(layer):
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def _quant_weight(fmt, method, W, H, hr, percdamp):
    Wf = W.float()
    if hr is not None:
        Wf = block_rotate_last(Wf, hr)
        if H is not None:
            H = rotate_hessian(H, hr)
    fn = METHODS[method]
    Wi, g = fn(fmt, Wf, H, percdamp=percdamp) if method in NEEDS_HESSIAN else fn(fmt, Wf)
    return Wi, g


@torch.no_grad()
def quantize_model(model, tok, fmt: Format, method: str, had: bool, device,
                   nsamples=128, seqlen=2048, percdamp=0.01, calib=None):
    """Returns {linear_name: (W_int fp32, g)} for every decoder-layer linear.
    Also leaves the model's linear weights set to the dequantized (unrotated) values."""
    hr = hadamard(fmt.B, device) if had else None
    layers = model.model.layers
    qres = {}

    if method not in NEEDS_HESSIAN:
        for li, layer in enumerate(layers):
            for n, lin in _linears(layer).items():
                Wi, g = _quant_weight(fmt, method, lin.weight.data.to(device), None, hr, percdamp)
                qres[f"model.layers.{li}.{n}"] = (Wi.cpu(), None if g is None else g.cpu())
        return qres

    if calib is None:
        calib = get_wikitext2_calib(tok, nsamples, seqlen)
    calib = calib.to(device)

    # --- capture layer-0 inputs
    cache = {"args": None, "kwargs": None}
    inps = []

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *args, **kwargs):
            inps.append(args[0] if args else kwargs.pop("hidden_states"))
            if cache["kwargs"] is None:
                cache["args"] = args[1:]
                cache["kwargs"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(calib.shape[0]):
        try:
            model(calib[i:i + 1], use_cache=False)
        except ValueError:
            pass
    layers[0] = layers[0].m
    kw = cache["kwargs"]
    kw.pop("past_key_values", None)
    kw.pop("past_key_value", None)
    kw["use_cache"] = False

    def run_layer(layer, xs):
        outs = []
        for x in xs:
            o = layer(x, *cache["args"], **kw)
            outs.append(o[0] if isinstance(o, (tuple, list)) else o)
        return outs

    t0 = time.time()
    for li, layer in enumerate(layers):
        lins = _linears(layer)
        for group in SEQ_GROUPS:
            Hs = {n: None for n in group}
            cnt = {n: 0 for n in group}

            def mk(n):
                def hook(_m, inp, _out):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    Hs[n] = x.T @ x if Hs[n] is None else Hs[n] + x.T @ x
                    cnt[n] += x.shape[0]
                return hook

            hs = [lins[n].register_forward_hook(mk(n)) for n in group]
            run_layer(layer, inps)
            for h in hs:
                h.remove()
            for n in group:
                lin = lins[n]
                H = Hs[n] / cnt[n]
                Wi, g = _quant_weight(fmt, method, lin.weight.data, H, hr, percdamp)
                deq = Wi if g is None else Wi * g
                if hr is not None:
                    deq = block_rotate_last(deq, hr)   # back to the unrotated basis (R^-1 = R)
                lin.weight.data = deq.to(lin.weight.dtype)
                qres[f"model.layers.{li}.{n}"] = (Wi.cpu(), None if g is None else g.cpu())
                del Hs[n]
        inps = run_layer(layer, inps)
        log(f"layer {li}/{len(layers)} quantized ({method}, {fmt.name}, had={had}) "
            f"t={time.time() - t0:.0f}s")
    return qres


def install_qlinears(model, qres, fmt: Format, act: str | None, had: bool, device):
    hr = hadamard(fmt.B, device) if had else None
    n = 0
    for name, (Wi, g) in qres.items():
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        lin = getattr(parent, child)
        ql = QLinear(Wi.to(device), None if g is None else g.to(device), lin.bias, fmt, act, hr)
        setattr(parent, child, ql)
        n += 1
    return n

