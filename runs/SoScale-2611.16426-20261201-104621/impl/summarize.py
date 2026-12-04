"""Paper-vs-ours tables (per task + Avg./Rel.; GSM8K strict-match) from claims/*/stdout.log.
Usage: python impl/summarize.py <run_dir> [model]   (default model qwen3-8b)"""
import re
import sys
from pathlib import Path

import yaml

TASKS = ["gsm8k", "hellaswag", "mmlu", "arc_challenge", "arc_easy", "boolq", "piqa"]
ROWS = ["rtn", "gptq", "blockrot", "scalesearch", "soscale", "soscale-had", "mserec",
        "scalesearch-w", "soscale-w", "soscale-had-w"]
NAMES = {"rtn": "RTN", "gptq": "GPTQ", "blockrot": "BlockRotation", "scalesearch": "ScaleSearch",
         "soscale": "**SoScale**", "soscale-had": "**SoScale w/ Had.**", "mserec": "MSE + recovery (Tab. 4)",
         "scalesearch-w": "ScaleSearch-w (Tab. 3)", "soscale-w": "**SoScale-w** (Tab. 3)",
         "soscale-had-w": "**SoScale-w w/ Had.** (Tab. 3)"}


def scores(log: Path):
    if not log.exists():
        return None
    txt = log.read_text(errors="replace")
    if "avg_acc:" not in txt:
        return None
    out = {}
    for t in TASKS:
        key = "gsm8k_strict_match" if t == "gsm8k" else t   # paper = strict-match
        m = re.search(rf"^{key}: ([0-9.]+)$", txt, re.M)
        out[t] = float(m.group(1)) if m else None
    m = re.search(r"^avg_acc_strict: ([0-9.]+)$", txt, re.M)
    if not m:
        return None
    out["avg"] = float(m.group(1))
    return out


def main():
    rd = Path(sys.argv[1])
    model = sys.argv[2] if len(sys.argv) > 2 else "qwen3-8b"
    spec = yaml.safe_load((rd / "spec.yaml").read_text())
    paper = {c["id"]: c["expected"] for c in spec["claims"]}
    bf = scores(rd / "claims" / f"{model}-bf16" / "stdout.log")
    pbf = paper[f"{model}-bf16"]
    hdr = ("| format | method | " + " | ".join(TASKS) + " | Avg. ours | Avg. paper | diff | Rel. ours | Rel. paper |")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))

    def row(fmt, name, s, p):
        cells = " | ".join("—" if (s is None or s[t] is None) else f"{s[t]:.4f}" for t in TASKS)
        ours = "—" if s is None else f"{s['avg']:.2f}"
        d = "—" if s is None else f"{s['avg'] - p:+.2f}"
        rel = "—" if (s is None or bf is None) else f"{s['avg'] / bf['avg']:.4f}"
        print(f"| {fmt} | {name} | {cells} | {ours} | {p:.2f} | {d} | {rel} | {p / pbf:.4f} |")

    row("BF16", "—", bf, pbf)
    for fmt in ("mxfp4", "nvfp4", "hif4"):
        for r in ROWS:
            cid = f"{model}-{fmt}-{r}"
            if cid not in paper:
                continue
            row(fmt.upper().replace("HIF4", "HiF4"), NAMES[r],
                scores(rd / "claims" / cid / "stdout.log"), paper[cid])


if __name__ == "__main__":
    main()
