"""Manual driver for the from-scratch run stage (no setup loop): run each claim's
entrypoint via paper-reprise's own from-scratch executor (writes claims/<id>/stdout.log
+ actual_config.json), then `paper-reprise report <run_dir>` renders the reports.

Usage (from the repo root, with the repo .venv that has paper_reprise installed):
  HIP_VISIBLE_DEVICES=<idle gpu> .venv/bin/python <run_dir>/impl/drive.py <run_dir> <claim_id>...
Claims that already have an `avg_acc:` line in their stdout.log are skipped (resumable).
"""
import json
import subprocess
import sys
from pathlib import Path

from paper_reprise import runexec
from paper_reprise.fromscratch import make_fromscratch_run_executor
from paper_reprise.rundir import RunDir

runexec._EVAL_TIMEOUT_S = 12 * 3600   # quantize (GPTQ/SoScale) + 7-task eval can exceed 2h

ROOT = Path(sys.argv[1]).resolve()
rd = RunDir.open(ROOT)
spec = rd.read_spec()
arts = {a.id: a for a in spec.artifacts}
claims = {c.id: c for c in spec.claims}
executor = make_fromscratch_run_executor()

for cid in sys.argv[2:]:
    c = claims[cid]
    cdir = rd.claim_dir(cid)
    log = cdir / "stdout.log"
    if log.exists() and "avg_acc:" in log.read_text(errors="replace"):
        print(f"[drive] {cid}: already done, skip", flush=True)
        continue
    print(f"[drive] running {cid} ...", flush=True)
    try:
        meta = executor(c, arts[c.artifact], cdir)
        print(f"[drive] {cid}: ok in {meta['minutes']:.1f} min", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[drive] {cid}: FAILED: {e}", flush=True)

try:
    env_py = str((ROOT / "env" / "bin" / "python").resolve())
    probe = ("import json,torch,transformers,lm_eval;print(json.dumps({'torch':torch.__version__,"
             "'transformers':transformers.__version__,'lm_eval':getattr(lm_eval,'__version__','unknown'),"
             "'cuda':torch.version.cuda or 'unknown','rocm':getattr(torch.version,'hip',None) or 'unknown',"
             "'pip_freeze':''}))")
    out = subprocess.check_output([env_py, "-c", probe], text=True, stderr=subprocess.DEVNULL).strip()
    (ROOT / "env_snapshot.json").write_text(json.dumps(json.loads(out.splitlines()[-1]), indent=2))
except Exception as e:  # noqa: BLE001
    print(f"[drive] env_snapshot skipped: {e}")
print("[drive] done.", flush=True)
