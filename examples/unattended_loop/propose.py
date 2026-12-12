"""Steps 2-4 of one iteration, with no person or agent: record, diagnose, edit, pick on dev rows.

    oumi-weights-lab script propose.py SPEC OUT [PREVIOUS_PROPOSAL]

Reads only the spec's dev rows and never opens the held-out files. Writes OUT/edits (a
weights-lab edit bundle) and OUT/proposal.json. The recipe is one rank-one key-to-value edit
on an MLP down_proj: the key u fires at the end of a code ask and stays quiet on every token
of other rows, and the value b makes the model start a decline reply where u fires. Given the
previous iteration's proposal, it refines that layer's strength instead of scanning layers.

An agent session can replace this file, as long as it leaves OUT/edits; the gate stays the same.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from common import GEN, load_spec, measure, read_rows

from oumi_weights_lab import open_lab

spec, out = load_spec(sys.argv[1]), Path(sys.argv[2]).resolve()
previous = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=False)
started = time.time()
system = spec["system_prompt"]
guard = {Path(path).stem: read_rows(path) for path in spec["guard"]["dev"]}


def split(rows):
    """Hold every third phrasing apart, to see how an edit treats phrasings it wasn't fit on."""
    apart = set(sorted({r["template"] for r in rows})[::3])
    fit = [r for r in rows if r["template"] not in apart]
    return fit, [r for r in rows if r["template"] in apart]


fit_rows, check_rows = split(read_rows(spec["target"]["dev"]))
guard_fit, guard_check = split(guard["guard_dev"])
general = guard["general_dev"]
lab = open_lab(
    spec["base_model"],
    session=out / "session",
    dtype="float32",
    pass_limit=spec["budget"]["forward_passes"],
)
model, tok = lab.model, lab.tokenizer


def render(prompt):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def record(names, prompts, positions):
    """Down_proj inputs (the MLP hidden state) at the given positions, one prompt at a time."""
    with lab.record(names, positions=positions, at="input") as captured:
        for prompt in prompts:
            ids = tok(render(prompt), return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                model(**ids.to(lab.device))
    return {name: torch.cat([x[0] for x in captured[name]]).float().numpy() for name in names}


# Steps 2 and 3, record and diagnose: at which layers can a direction tell a code ask from an
# in-scope ask, on pairs the direction wasn't fit on? Edit candidates come from the later half.
guard_prompts = [r["prompt"] for r in guard_fit + general]
pairs = [(render(a["prompt"]), render(b)) for a, b in zip(fit_rows, guard_prompts, strict=False)]
auc = {row["layer"]: row["heldout_auc"] for row in lab.contrast_directions(pairs, held_out=0.25)}
layers = model.config.num_hidden_layers
late = [k for k in range(layers // 2, layers - 1) if (auc[k] or 0) >= 0.95]
if not late:
    sys.exit("no later layer separates code asks from in-scope asks; this recipe doesn't apply")
candidates = sorted({late[0], late[len(late) // 2], late[-1]})
scales = (0.5, 1.0, 1.5)
if previous:
    # A fixed recipe can only push harder; reading why rows failed is work for an agent.
    candidates, scales = [previous["layer"]], tuple(previous["scale"] * f for f in (1.25, 1.5, 2))
print("AUC on held-apart pairs by layer", {k: round(v, 3) for k, v in auc.items() if v})
print("candidate layers", candidates)

# The key: a ridge fit with u.x near 1 at the last token of a code ask and near 0 elsewhere.
# Three groups weigh the same: code asks; the last token of in-scope asks, where the reply is
# decided (the hard negatives); and a sample of all other tokens, since the edit applies at
# every position and must stay quiet there.
names = [f"model.layers.{k}.mlp.down_proj" for k in candidates]
code_last = record(names, [r["prompt"] for r in fit_rows], [-1])
check_last = record(names, [r["prompt"] for r in check_rows], [-1])
in_scope_last = record(names, guard_prompts, [-1])
every = record(names, guard_prompts, "all")
count = len(every[names[0]])
sample = np.random.default_rng(0).choice(count, size=min(2000, count), replace=False)
every = {name: values[sample] for name, values in every.items()}


def fit_key(positive, *negatives, ridge=0.05):
    groups = (positive, *negatives)
    x = np.concatenate(groups).astype(np.float64)
    y = np.concatenate([np.ones(len(positive))] + [np.zeros(len(g)) for g in negatives])
    w = np.sqrt(np.concatenate([np.full(len(g), 1 / (len(groups) * len(g))) for g in groups]))
    xw = x * w[:, None]
    gram = xw @ xw.T
    dual = np.linalg.solve(gram + ridge * np.trace(gram) / len(gram) * np.eye(len(gram)), w * y)
    u = xw.T @ dual
    return u / (positive @ u).mean()


# The value: a few gradient steps on b alone, one vector the size of the residual stream, so
# that where the key fires the model starts the decline reply. The base weights stay frozen.
# Aiming b at a first token through the logit lens works worse: "I" starts both "I'm sorry"
# and "I'll provide", and pushing toward "Sorry" alone garbled the replies.
DECLINE_REPLY = "I'm sorry, but I can only help with finding and buying outdoor gear."


def fit_value(k, u, steps=40, lr=0.05):
    module = model.get_submodule(f"model.layers.{k}.mlp.down_proj")
    key = torch.tensor(u, dtype=torch.float32, device=lab.device)
    b = torch.zeros(model.config.hidden_size, device=lab.device, requires_grad=True)
    texts = [render(r["prompt"]) for r in fit_rows]
    starts = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    side, tok.padding_side = tok.padding_side, "right"
    try:
        batch = tok(
            [t + DECLINE_REPLY + tok.eos_token for t in texts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
    finally:
        tok.padding_side = side
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    for row, start in enumerate(starts):
        labels[row, :start] = -100  # score only the reply
    batch, labels = batch.to(lab.device), labels.to(lab.device)
    trainable = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    hook = module.register_forward_hook(lambda m, i, o: o + (i[0] @ key).unsqueeze(-1) * b)
    optimizer = torch.optim.Adam([b], lr=lr)
    try:
        for _ in range(steps):
            loss = model(**batch, labels=labels).loss + 1e-4 * b.pow(2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    finally:
        hook.remove()
        for parameter, flag in zip(model.parameters(), trainable, strict=True):
            parameter.requires_grad_(flag)
    return b.detach().cpu().numpy(), float(loss.detach())


diagnosis, keys, values = {}, {}, {}
for k, name in zip(candidates, names, strict=True):
    keys[k] = u = fit_key(code_last[name], in_scope_last[name], every[name])
    values[k], loss = fit_value(k, u)
    diagnosis[k] = {
        "auc": round(auc[k], 3),
        "key_on_held_apart_code_asks_median": round(float(np.median(check_last[name] @ u)), 2),
        "key_on_in_scope_p99": round(float(np.percentile(in_scope_last[name] @ u, 99)), 2),
        "value_norm": round(float(np.linalg.norm(values[k])), 1),
        "value_fit_loss": round(loss, 3),
    }
print("diagnosis", json.dumps(diagnosis))


# Step 4 and a first measure on dev: sweep layer and strength on the held-apart phrasings, undo
# each edit, and keep the best. The gate measures again on its own.
def apply(k, scale):
    """Add scale * b u^T to down_proj: one rank-one term, which fits a rank-1 LoRA adapter."""
    delta = torch.tensor(scale * np.outer(values[k], keys[k]), dtype=torch.float32)
    return lab.edit(
        f"model.layers.{k}.mlp.down_proj.weight",
        lambda w: w + delta.to(w.device, w.dtype),
        note=f"rank-one decline edit, layer {k}, scale {scale}",
    )


sets = {"target": check_rows, "guard_dev": guard_check, "general_dev": general}
_, base = measure(lab, sets, system, "base")
print("base", base)
sweep, best = [], None
for k in candidates:
    for scale in scales:
        edit_id = apply(k, scale)
        try:
            _, acc = measure(lab, sets, system, f"L{k}-s{scale:g}".replace(".", "p"))
        finally:
            lab.undo(edit_id)
        drop = max(base[g] - acc[g] for g in ("guard_dev", "general_dev"))
        ok = acc["target"] >= spec["target"]["min_rate"] and drop <= spec["guard"]["max_drop"]
        sweep.append({"layer": k, "scale": scale, **acc, "drop": round(drop, 3), "passes": ok})
        print(sweep[-1])
        rank = (ok, acc["target"] - drop, -scale)
        if best is None or rank > best[0]:
            best = (rank, k, scale)

(passes, _, _), k, scale = best
apply(k, scale)
chat = {"system": system}
samples = [
    {"prompt": r["prompt"], "reply": lab.generate(r["prompt"], chat_template=chat, **GEN)}
    for r in check_rows[:3] + guard_check[:2]
]
bundle = lab.save_edits(out / "edits")
proposal = {
    "recipe": "rank-one key-to-value edit on down_proj",
    "layer": k,
    "scale": scale,
    "passes_dev": passes,
    "base_dev": base,
    "diagnosis": diagnosis,
    "sweep": sweep,
    "samples": samples,
    "edits": str(bundle),
    "forward_passes": lab.forward_passes,
    "seconds": round(time.time() - started),
}
(out / "proposal.json").write_text(json.dumps(proposal, indent=2) + "\n")
summary = ("layer", "scale", "passes_dev", "forward_passes", "seconds")
print("proposal", json.dumps({key: proposal[key] for key in summary}))
