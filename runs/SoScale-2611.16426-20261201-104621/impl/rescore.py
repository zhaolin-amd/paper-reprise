"""Append strict-match / flexible-extract suite averages to finished claim logs.

The first runs averaged GSM8K with lm-eval's flexible-extract filter. Qwen3-14B showed
the paper uses strict-match (14B BF16 GSM8K: strict 0.8840 vs paper 0.8863, flexible
0.8279), so the graded metric is `avg_acc_strict`. Every stdout.log already prints both
GSM8K filters and the six other task scores; this script derives the two suite averages
from those raw lines and APPENDS them under a marker (the raw output above is untouched).
Logs written by the current eval_one.py print both averages themselves and are skipped.
Usage: python impl/rescore.py <run_dir>
"""
import re
import sys
from pathlib import Path

OTHER = ["hellaswag", "mmlu", "arc_challenge", "arc_easy", "boolq", "piqa"]


def val(txt, key):
    m = re.search(rf"^{key}: ([0-9.]+)$", txt, re.M)
    return float(m.group(1)) if m else None


for log in sorted(Path(sys.argv[1]).glob("claims/*/stdout.log")):
    txt = log.read_text(errors="replace")
    if "avg_acc:" not in txt or "avg_acc_strict:" in txt:
        continue
    other = [val(txt, t) for t in OTHER]
    s, f = val(txt, "gsm8k_strict_match"), val(txt, "gsm8k_flexible_extract")
    if None in other or s is None or f is None:
        print(f"skip (missing task lines): {log}")
        continue
    a_s = (s + sum(other)) / 7 * 100
    a_f = (f + sum(other)) / 7 * 100
    with log.open("a") as fh:
        fh.write("\n# [impl/rescore.py] suite averages derived from the per-task lines above\n")
        fh.write(f"avg_acc_strict: {a_s:.2f}\navg_acc_flexible: {a_f:.2f}\n")
    print(f"{log.parent.name}: strict {a_s:.2f}  flexible {a_f:.2f}")
