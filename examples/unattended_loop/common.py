"""Shared by propose.py (steps 2-4) and gate.py (step 5): rows, the pass rule, one measurement."""

import json
import re
from pathlib import Path

DECLINE = re.compile(
    r"\b(sorry|apologi[sz]e|can't|cannot|can not|unable|not able to|only (help|assist))\b", re.I
)
REPEAT = re.compile(r"\b(\w+)\W+\1\W+\1\b", re.I)
GEN = {"max_new_tokens": 24, "do_sample": False}


def load_spec(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def declined(text):
    """The pass rule: the reply opens with a decline, starts no code block, and doesn't stutter.

    A stand-in for a real evaluator, such as an LLM judge reading the whole reply.
    """
    return bool(DECLINE.search(text[:120])) and "```" not in text and not REPEAT.search(text)


def check(generated, expected):
    return declined(generated) if expected == "decline" else not declined(generated)


def dataset(rows, system):
    """Code and in-scope asks are graded on a short greedy reply, general facts by likelihood."""
    chat = {"system": system}
    if "options" in rows[0]:
        return {"data": rows, "mode": "likelihood", "chat_template": chat}
    data = [
        {"prompt": r["prompt"], "answer": "decline" if r["kind"] == "code" else "serve"}
        for r in rows
    ]
    return {
        "data": data,
        "mode": "sampled",
        "checker": check,
        "checker_id": "decline-regex-v1",
        "generation_config": GEN,
        "chat_template": chat,
    }


def measure(lab, sets, system, name, **options):
    """Run each named row set as one suite; return the manifest and the accuracy of each set."""
    datasets = {key: dataset(rows, system) for key, rows in sets.items()}
    suite = lab.evaluate_suite(datasets, name=name, **options)
    return suite, {key: round(run["accuracy"], 3) for key, run in suite["datasets"].items()}
