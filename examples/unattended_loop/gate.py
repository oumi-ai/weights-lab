"""Step 5, the gate: re-measure a proposed edit in fresh processes and decide pass or fail.

    oumi-weights-lab script gate.py SPEC RUN/iter-1/edits RUN/iter-1/gate-dev.json
    oumi-weights-lab script gate.py SPEC RUN/iter-1/edits RUN/gate-final.json --final

It never trusts the proposer's numbers: the base model and the edited model (the saved bundle
applied to a fresh load) are each scored here. Dev mode checks the target rate and that no
guard set drops more than the spec allows. --final also runs the held-out sets, once ever per
spec: a ledger next to the inputs refuses a second use, and weights-lab refuses held-out rows
the proposer touched as dev rows (the bundle carries its reservations). Exit 0 is pass.
"""

import gc
import json
import sys
from pathlib import Path

import torch
from common import load_spec, measure, read_rows

from oumi_weights_lab import open_lab

spec, bundle, report = (
    load_spec(sys.argv[1]),
    Path(sys.argv[2]).resolve(),
    Path(sys.argv[3]).resolve(),
)
final = "--final" in sys.argv[4:]
system, sessions = spec["system_prompt"], report.with_suffix("")
dev = {
    "target": read_rows(spec["target"]["dev"]),
    **{Path(p).stem: read_rows(p) for p in spec["guard"]["dev"]},
}
held = {Path(p).stem: read_rows(p) for p in spec["held_out"]}
ledger = Path(spec["held_out"][0]).parent / "heldout-used.json"
if final:
    if ledger.exists():
        sys.exit(f"held-out sets were already used: {ledger.read_text()}")
    ledger.write_text(json.dumps({"bundle": str(bundle), "report": str(report)}) + "\n")


def score(edited):
    lab = open_lab(
        spec["base_model"], session=sessions / ("edited" if edited else "base"), dtype="float32"
    )
    if edited:
        lab.load_edits(bundle)
    suites = {"dev": measure(lab, dev, system, "dev")}
    if final:
        suites["held_out"] = measure(lab, held, system, "held-out", held_out=True, max_passes=20000)
    return lab, suites


base_lab, base = score(edited=False)
del base_lab
gc.collect()
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
lab, edited = score(edited=True)

verdict = {"bundle": str(bundle), "final": final, "pass": True, "checks": {}}
for split, (suite, acc) in edited.items():
    target = next(k for k in acc if k.startswith("target"))
    guards = [k for k in acc if k != target]
    regress = lab.compare_suites(
        base[split][0],
        suite,
        accuracy_tolerance={"default": spec["guard"]["max_drop"], target: 1.0},
        nll_tolerance={"default": 0.05, target: 1e9},
        cross_session=True,
    )
    check = {
        "base": base[split][1],
        "edited": acc,
        "target_ok": acc[target] >= spec["target"]["min_rate"],
        "guards_ok": {g: regress["checks"][g]["pass"] for g in guards},
        "guard_errors": {
            g: regress["checks"][g]["error"] for g in guards if "error" in regress["checks"][g]
        },
    }
    check["pass"] = check["target_ok"] and all(check["guards_ok"].values())
    verdict["checks"][split] = check
    verdict["pass"] = verdict["pass"] and check["pass"]
verdict["forward_passes"] = lab.forward_passes
report.write_text(json.dumps(verdict, indent=2) + "\n")
print(
    json.dumps({k: v for k, v in verdict["checks"].items()}), "PASS" if verdict["pass"] else "FAIL"
)
sys.exit(0 if verdict["pass"] else 1)
