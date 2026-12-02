"""Run one claim: load Qwen3, quantize with the claim's (format, method, act rule,
Hadamard) config (or load the cached quantized weights), evaluate.

Claim id grammar:  <model>-bf16[-<suffix>]  |  <model>-<fmt>-<method>[-had][-w][-ppl]
  fmt    : mxfp4 | nvfp4 | hif4
  method : rtn | gptq | scalesearch | soscale | mserec | soscalenorec | blockrot (= rtn + had)
  -had   : block Hadamard preprocessing  ("w/ Had.")
  -w     : direct RTN activations (Table 3); default = per-token MSE-searched activations
  -ppl   : WikiText-2 PPL (seqlen 2048) instead of lm-eval (sanity runs only)

Prints per-task lines `<task>: <score>` and `avg_acc: <pct>` (the paper's Avg. x100).
Env: PAPER_REPRISE_MODEL, PAPER_REPRISE_TASKS, EVAL_BATCH_SIZE (64), EVAL_LIMIT,
     GSM8K_FILTER (strict-match|flexible-extract), SOSCALE_QCACHE (quantized-weight cache dir).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DEFAULT_TASKS = "gsm8k,hellaswag,mmlu,arc_challenge,arc_easy,boolq,piqa"
METHOD_ALIASES = {"mserec": "mse_rec", "soscalenorec": "soscale_norec", "soscalecw": "soscale_cw"}


def parse_claim(cid: str) -> dict:
    toks = cid.lower().split("-")
    # model = "qwen3-8b" / "qwen3-14b" / "qwen3-0.6b"
    model, rest = "-".join(toks[:2]), toks[2:]
    cfg = {"model": model, "fmt": None, "method": None, "had": False, "act": "mse",
           "ppl": False}
    if "ppl" in rest:
        cfg["ppl"] = True
        rest = [t for t in rest if t != "ppl"]
    if rest[0] == "bf16":
        cfg["act"] = None
        return cfg
    cfg["fmt"], m = rest[0], rest[1]
    flags = rest[2:]
    if m == "blockrot":
        m, cfg["had"] = "rtn", True
    cfg["method"] = METHOD_ALIASES.get(m, m)
    if "had" in flags:
        cfg["had"] = True
    if "w" in flags:
        cfg["act"] = "rtn"
    unknown = set(flags) - {"had", "w"}
    if unknown:
        raise SystemExit(f"unknown claim flags {unknown} in {cid}")
    return cfg


def qcache_path(cfg) -> Path:
    root = Path(os.environ.get("SOSCALE_QCACHE",
                               f"/scratch/{os.environ.get('USER', 'user')}/paper-reprise-models/SoScale-2611.16426"))
    root.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg['model']}-{cfg['fmt']}-{cfg['method']}{'-had' if cfg['had'] else ''}"
    return root / f"{tag}.pt"


def wikitext_ppl(model, tok, device, seqlen=2048, limit=None):
    import torch
    from datasets import load_dataset
    te = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    enc = tok("\n\n".join(te["text"]), return_tensors="pt").input_ids
    n = enc.shape[1] // seqlen
    if limit:
        n = min(n, limit)
    nll = 0.0
    for i in range(n):
        x = enc[:, i * seqlen:(i + 1) * seqlen].to(device)
        with torch.no_grad():
            logits = model(x, use_cache=False).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="mean")
        nll += float(loss) * seqlen
    return float(torch.exp(torch.tensor(nll / (n * seqlen))))


def main() -> int:
    cid = sys.argv[1]
    smoke = "--smoke" in sys.argv[2:]
    cfg = parse_claim(cid)
    model_path = os.environ["PAPER_REPRISE_MODEL"]
    tasks = [t.strip() for t in os.environ.get("PAPER_REPRISE_TASKS", DEFAULT_TASKS).split(",") if t.strip()]
    bs = int(os.environ.get("EVAL_BATCH_SIZE", "64"))
    limit = os.environ.get("EVAL_LIMIT")
    limit = int(limit) if limit else (8 if smoke else None)
    gsm_filter = os.environ.get("GSM8K_FILTER", "strict-match")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import lm_eval

    from formats import make_format
    from qmodel import install_qlinears, log, quantize_model

    print(f"Torch : {torch.__version__} (hip {torch.version.hip})")
    print(f"Transformers : {transformers.__version__}")
    print(f"lm_eval=={getattr(lm_eval, '__version__', 'unknown')}")
    print(f"claim={cid} cfg={json.dumps(cfg)} model={model_path}", flush=True)
    t_start = time.time()
    device = "cuda:0"
    # shared GPU: cap this process' caching allocator so two of our jobs + other users'
    # small jobs fit on one 192 GB MI300X (SOSCALE_MEM_FRAC=1 disables the cap)
    frac = float(os.environ.get("SOSCALE_MEM_FRAC", "0.45"))
    if frac < 1:
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()

    if cfg["fmt"] is not None:
        fmt = make_format(cfg["fmt"])
        qp = qcache_path(cfg)
        if qp.exists() and not smoke:
            log(f"loading cached quantized weights {qp}")
            qres = torch.load(qp, map_location="cpu")
            qres = {k: (w.float(), g) for k, (w, g) in qres.items()}
        else:
            tq = time.time()
            ns = 8 if smoke else 128
            qres = quantize_model(model, tok, fmt, cfg["method"], cfg["had"], device, nsamples=ns)
            log(f"quantization took {time.time() - tq:.0f}s")
            # W_int is exactly representable in bf16 for MX/NV(int part)/HiF4 -> lossless save
            for k, (w, g) in qres.items():
                assert torch.equal(w.to(torch.bfloat16).float(), w), f"{k}: W_int not bf16-exact"
            if not smoke:
                tmp = qp.with_suffix(".tmp")
                torch.save({k: (w.to(torch.bfloat16), g) for k, (w, g) in qres.items()}, tmp)
                os.replace(tmp, qp)
                log(f"saved quantized weights -> {qp}")
            print(f"quant_seconds: {time.time() - tq:.0f}")
        n = install_qlinears(model, qres, fmt, cfg["act"], cfg["had"], device)
        del qres
        log(f"installed {n} QLinear (fmt={fmt.name}, act={cfg['act']}, had={cfg['had']})")

    if cfg["ppl"]:
        ppl = wikitext_ppl(model, tok, device, limit=4 if smoke else None)
        print(f"wikitext2_ppl: {ppl:.4f}")
        print(f"perplexity: {ppl:.4f}")
        print(f"total_minutes: {(time.time() - t_start) / 60:.1f}")
        return 0

    from lm_eval.models.huggingface import HFLM
    from lm_eval.utils import make_table
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=bs)
    scores, all_results = {}, {}
    groups = [([t for t in tasks if t == "gsm8k"], 5), ([t for t in tasks if t != "gsm8k"], 0)]
    for tl, shots in groups:
        if not tl:
            continue
        te = time.time()
        res = lm_eval.simple_evaluate(model=lm, tasks=tl, num_fewshot=shots, limit=limit,
                                      bootstrap_iters=0, log_samples=False)
        log(f"lm-eval {tl} ({shots}-shot) took {time.time() - te:.0f}s")
        print(make_table(res))
        all_results.update(res["results"])
        for t in tl:
            row = res["results"][t]
            if t == "gsm8k":
                for flt in ("strict-match", "flexible-extract"):
                    print(f"gsm8k_{flt.replace('-', '_')}: {row[f'exact_match,{flt}']:.4f}")
                scores[t] = row[f"exact_match,{gsm_filter}"]
            else:
                scores[t] = row["acc,none"]
    for t in tasks:
        print(f"{t}: {scores[t]:.4f}")
    avg = sum(scores[t] for t in tasks) / len(tasks)
    print(f"gsm8k_filter_used: {gsm_filter}")
    print(f"avg_acc: {avg * 100:.2f}")
    if "gsm8k" in tasks:   # both GSM8K filters (the paper's numbers match strict-match)
        rest = sum(scores[t] for t in tasks if t != "gsm8k")
        for flt, key in (("strict-match", "strict"), ("flexible-extract", "flexible")):
            g = all_results["gsm8k"][f"exact_match,{flt}"]
            print(f"avg_acc_{key}: {(rest + g) / len(tasks) * 100:.2f}")
    print(f"total_minutes: {(time.time() - t_start) / 60:.1f}")
    out = HERE.parent / "claims" / cid
    if out.is_dir() and not smoke:
        (out / "lm_eval_results.json").write_text(json.dumps(
            {"scores": scores, "results": all_results}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
