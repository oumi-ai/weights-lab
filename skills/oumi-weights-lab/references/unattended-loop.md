# Run the loop without a person

When an edit has to be proposed and accepted with nobody watching, split the work. A
proposer records, diagnoses and edits on dev rows. A gate it can't influence measures in
its own sessions and decides. The gate's numbers are the only ones that count.

- **The proposer** sees dev rows only; don't give it the held-out files. It makes its edits
  through `lab.edit`, `lab.zero`, `lab.swap` or `lab.project_out`, picks one on dev rows,
  and saves it with `lab.save_edits(path)`. To see whether an edit generalizes before the
  gate does, hold whole phrasings of the dev rows apart from the fit and sweep on those.
- **The gate** opens two fresh sessions: the base model, and the base model with
  `lab.load_edits(bundle)`. It scores the same suites in each and compares them.
- **Held-out runs once,** on the first candidate that passes dev. If it fails, stop: the
  set is spent.

```python
from oumi_weights_lab import open_lab

base = open_lab(model_id, session="gate/base")
before = base.evaluate_suite(dev_sets, name="dev")
edited = open_lab(model_id, session="gate/edited")
edited.load_edits(bundle)  # before any forward pass in this session
after = edited.evaluate_suite(dev_sets, name="dev")
verdict = edited.compare_suites(
    before,
    after,
    accuracy_tolerance={"default": 0.05, "target": 1.0},  # guard sets may drop 5 points
    nll_tolerance={"default": 0.05, "target": 1e9},  # mean answer NLL may rise 0.05
    cross_session=True,  # the two suites come from different sessions
)
target_ok = after["datasets"]["target"]["accuracy"] >= 0.9
passed = verdict["pass"] and target_ok
```

`compare_suites` checks only for drops, so test the target against its own threshold, and
exempt it from the drop checks. The NLL tolerance defaults to 0, which fails a likelihood set
on any rise; sampled sets have no NLL and pass that check.
Without `cross_session=True` every dataset fails with a session mismatch. That is the
safe failure, but it hides the real result.

For the final candidate, both sessions run the held-out sets with `held_out=True` and an
explicit `max_passes`. A bundle carries the proposer's dev reservations, so the gate's
held-out run refuses any row the proposer evaluated as dev. The lab tracks reservations
per session, so record held-out use across sessions yourself, such as with a file next to
the held-out rows that the gate checks before it runs.

A bundle also carries the proposer's forward-pass count and cap into the gate's edited
session, and the cap can't be raised there. Size the budget for both.

## What the inputs need

- A pass rule a program can check for the target rows, and a threshold.
- Guard rows the edit must leave alone, each set with the largest drop allowed. Phrase
  the in-scope rows many ways, including ways that resemble the target. An edit fit on
  a few phrasings passes dev and then fires on an unseen phrasing of an in-scope ask.
- Held-out rows, given only to the gate.
- A budget: forward passes, iterations and wall time.

Don't cap which weights or how many an edit changes; the guard sets limit side effects.
When the gate fails on held-out, fix the inputs (more varied guard rows), not the loop,
and write new held-out rows.

Scripts and snippets run as trusted Python with the user's filesystem and network access.
An agent proposer's code belongs in a sandbox, such as
[bubblewrap](https://github.com/containers/bubblewrap) on Linux: no network, read-only
model files, and only the session directory writable. The pass cap counts inside the same
process as that code, so it isn't a security boundary; also cap compute at the job level.

Worked example: [`examples/unattended_loop`](https://github.com/oumi-ai/weights-lab/tree/main/examples/unattended_loop)
runs propose, gate and held-out end to end on Qwen2.5-0.5B-Instruct.
