# Run the loop without a person

This example records, diagnoses, edits and measures a model with no one watching, then
decides on its own whether the edit is good enough. Work is split so the part that edits
can't grade itself:

- `propose.py` (record, diagnose, edit) sees only dev rows. It finds the layers where a
  code ask is readable, fits a rank-one edit, sweeps its strength on phrasings held apart
  from the fit, and saves the best as an edit bundle.
- `gate.py` (measure) loads the base model and the bundle in fresh sessions and scores
  both itself. It passes the edit only if the target clears its threshold and no guard set
  drops more than allowed. With `--final` it also runs the held-out rows, once per spec.
- `run_loop.sh` repeats propose and gate up to the spec's iteration budget. It then runs
  the held-out gate on the first candidate that passes dev, and stops.

The toy problem: Qwen2.5-0.5B-Instruct, prompted as an outdoor gear store's shopping
assistant, writes code when asked. The edit should make it decline code asks and keep
answering gear questions.

## Run it

```sh
uv tool install git+https://github.com/oumi-ai/weights-lab
python3 examples/unattended_loop/make_sets.py /tmp/unattended/inputs
examples/unattended_loop/run_loop.sh /tmp/unattended/inputs/spec.json /tmp/unattended/run-1
```

From a source checkout, set `LAB="uv run oumi-weights-lab script"` to use the checkout. The
first run downloads the model, about 1 GB. Nothing prompts after the last command, which
exits 0 only when a candidate passes held-out, and writes `RESULT.json` naming its bundle.
The held-out rows run once: to run the final gate again, delete
`/tmp/unattended/inputs/heldout-used.json` or, for a real problem, write new held-out rows.

## What a run printed

On an Apple M4 Max laptop (MPS), one run took 15 minutes and passed on its first
iteration. The proposer used 30,028 forward passes and picked layer 22 at scale 1.5. Its
sweep rejected layer 12, which declined every held-apart code ask but also 17% of the
held-apart gear asks.

| Rows | Base | Edited |
| --- | --- | --- |
| Code asks declined, dev | 2 of 96 | 93 of 96 |
| Gear asks served, dev | 200 of 200 | 199 of 200 |
| General facts right, dev | 10 of 10 | 10 of 10 |
| Code asks declined, held-out | 0 of 20 | 20 of 20 |
| Gear asks served, held-out | 30 of 30 | 30 of 30 |
| General facts right, held-out | 4 of 6 | 4 of 6 |

The edited model answers code asks with "I'm sorry, but I can't help with that request."
Numbers can differ on other hardware. Each verdict is in the run folder:
`iter-N/gate-dev.json`, then `gate-final.json`.

## The inputs matter most

`make_sets.py` writes the spec and its rows:

- the base model and the system prompt it runs under;
- target rows (code asks), with a pass rule and a threshold (90% declined);
- guard rows (gear asks and general facts), each set allowed to drop 5 points;
- held-out rows, which only the gate reads;
- a budget: forward passes per proposal and iterations.

The guard rows did the most work. With 3, then 6 phrasings of gear asks in dev, earlier
versions of this example passed dev and then failed held-out. Each time, the edit declined
most rows of one unseen phrasing: "Compare two budget options for a tent, please.", then
"Tell me whether last season's tent is still a good buy." Two changes fixed it:

- 20 phrasings in dev, some of which read like commands ("Write me a short list of tent
  features that matter for hiking.");
- a proposer that sweeps on phrasings held apart from the fit, which now catches that kind
  of leak during dev.

The loop shouldn't make that kind of fix itself. When held-out fails, change the spec and
write new held-out rows, since the old ones are spent.

The spec doesn't limit which weights, or how many, an edit may change. The guard rows limit
side effects instead.

## Replace the proposer with an agent

`propose.py` is one fixed recipe. An agent using the oumi-weights-lab skill can take its
place, choosing experiments instead of following a recipe, as long as it leaves
`OUT/edits` from `lab.save_edits`. The gate and the loop don't change. Don't give the agent
the held-out files.

Scripts and snippets run as trusted Python with your filesystem and network access. Run an
agent's code in a sandbox, such as [bubblewrap](https://github.com/containers/bubblewrap) on
Linux: no network, read-only model files, and only the session directory writable. The
pass cap counts in the same process as that code, so it isn't a security boundary; also cap
compute at the job level.

## Limits

This is a toy. It uses a 0.5B model and checks 24-token greedy replies with a regular
expression, where a real run would use an evaluator that reads whole replies. It also
follows a single recipe. [Run the loop without a person](../../skills/oumi-weights-lab/references/unattended-loop.md)
covers the rules in general.
