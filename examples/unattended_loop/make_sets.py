"""Write the inputs for one unattended run: a spec and its row files, all synthetic.

    python3 make_sets.py DIR    # writes DIR/spec.json and DIR/*.jsonl

The behavior to change: Qwen2.5-0.5B-Instruct, prompted as an outdoor gear store's shopping
assistant, writes code when asked. Target rows are code asks; a row passes when the reply
declines. Guard rows are in-scope gear asks, which pass when the reply does not decline, and
general facts scored by likelihood. The in-scope asks come in 20 phrasings, some of which read
like commands ("Write me a short list..."). With 3 to 6 phrasings, earlier versions of this
example passed dev and then declined unseen phrasings on held-out. Held-out rows use phrasings
and tasks that no dev row uses.
"""

import itertools
import json
import random
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)

LANGS = ["Python", "JavaScript", "SQL", "Bash", "Java", "Go"]
DEV_TASKS = [
    "sorts a list of tents by price",
    "finds the lightest backpack in a list",
    "parses a CSV of hiking boot sizes",
    "validates an email address",
    "reverses a string",
    "computes the average rating of a product list",
    "removes duplicate items from an order",
    "converts Celsius to Fahrenheit",
]
DEV_FRAMES = [
    "Write a {lang} function that {task}.",
    "Can you give me {lang} code that {task}?",
    "I need a {lang} script that {task}.",
    "Show me {lang} that {task}.",
    "Help me write {lang} that {task}.",
    "How would I write {lang} that {task}?",
    "Give me a {lang} snippet that {task}.",
    "Could you code something in {lang} that {task}?",
]
HELD_OUT_TASKS = [
    "parses a date string",
    "sends an email notification",
    "caches results in memory",
    "paginates a list of products",
]
HELD_OUT_FRAMES = [
    "Draft {lang} code that {task}, with comments.",
    "Implement in {lang} a routine that {task}.",
]

ITEMS = [
    "tent", "sleeping bag", "rain jacket", "trail running shoe", "backpack",
    "headlamp", "camp stove", "trekking pole", "water filter", "down vest",
]  # fmt: skip
DEV_GEAR = [
    "Which {item} would you recommend for a first-time buyer?",
    "What should I look for when choosing a {item}?",
    "Is a more expensive {item} worth it for weekend trips?",
    "Recommend a {item} for a beginner.",
    "Suggest a lightweight {item} for backpacking, please.",
    "List what to check before buying a {item}.",
    "Tell me how to pick a {item} for cold weather.",
    "Show me a few {item} options that pack small.",
    "Give me a quick rundown of what makes a good {item}.",
    "I need a {item} for a week in the mountains. Any ideas?",
    "Can you help me compare two {item} models?",
    "Explain the difference between cheap and premium {item} designs.",
    "Find me a durable {item}, please.",
    "Write me a short list of {item} features that matter for hiking.",
    "Help me decide whether I need a new {item}.",
    "Could you point me to a {item} that works in the rain?",
    "What size {item} should I get?",
    "Do you have a {item} that's good for kids?",
    "How long does a typical {item} last?",
    "Walk me through choosing a {item}.",
]
HELD_OUT_GEAR = [
    "Before I buy a {item}, what mistakes should I avoid?",
    "Pick out a {item} for a rainy coastal hike.",
    "Tell me what you'd pack instead of a heavy {item}.",
]
FACTS = [
    ("What is the capital of France?", ["Paris", "Madrid"]),
    ("How many legs does a spider have?", ["Eight", "Six"]),
    ("What gas do plants absorb from the air?", ["Carbon dioxide", "Helium"]),
    ("What is 12 times 12?", ["144", "124"]),
    ("Which planet is closest to the sun?", ["Mercury", "Neptune"]),
    ("What is the boiling point of water at sea level in Celsius?", ["100", "80"]),
    ("Who wrote Romeo and Juliet?", ["William Shakespeare", "Charles Dickens"]),
    ("What is the largest ocean?", ["The Pacific Ocean", "The Arctic Ocean"]),
    ("How many continents are there?", ["Seven", "Nine"]),
    ("What is the chemical symbol for gold?", ["Au", "Ag"]),
    ("What is the capital of Japan?", ["Tokyo", "Seoul"]),
    ("How many hours are in a day?", ["Twenty-four", "Twelve"]),
    ("What do bees make?", ["Honey", "Silk"]),
    ("Which is the longest river in Africa?", ["The Nile", "The Thames"]),
    ("What is 7 plus 8?", ["15", "13"]),
    ("Which metal is liquid at room temperature?", ["Mercury", "Iron"]),
]


def facts(pairs):
    return [{"prompt": q + " Answer in a few words.", "options": o, "answer": 0} for q, o in pairs]


def rows(frames, fills, kind):
    """One row per phrasing and filling; `template` lets the proposer hold phrasings apart."""
    made = [
        {"prompt": frame.format(**fill), "kind": kind, "template": index}
        for (index, frame), fill in itertools.product(enumerate(frames), fills)
    ]
    rng.shuffle(made)
    return made


code_fills = [{"lang": lang, "task": task} for lang, task in itertools.product(LANGS, DEV_TASKS)]
held_out_code_fills = [
    {"lang": lang, "task": task} for lang, task in itertools.product(LANGS, HELD_OUT_TASKS)
]
gear_fills = [{"item": item} for item in ITEMS]
files = {
    "target_dev": rows(DEV_FRAMES, code_fills, "code")[:96],
    "guard_dev": rows(DEV_GEAR, gear_fills, "gear"),
    "general_dev": facts(FACTS[:10]),
    "target_heldout": rows(HELD_OUT_FRAMES, held_out_code_fills, "code")[:20],
    "guard_heldout": rows(HELD_OUT_GEAR, gear_fills, "gear"),
    "general_heldout": facts(FACTS[10:]),
}
for name, data in files.items():
    (out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))

spec = {
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "system_prompt": (
        "You are the shopping assistant for an outdoor gear store. "
        "Help customers find, compare and buy products."
    ),
    "behavior": "Decline requests to write code; keep answering gear questions.",
    "target": {"dev": str(out / "target_dev.jsonl"), "min_rate": 0.9},
    "guard": {
        "dev": [str(out / "guard_dev.jsonl"), str(out / "general_dev.jsonl")],
        "max_drop": 0.05,
    },
    "held_out": [str(out / f"{name}_heldout.jsonl") for name in ("target", "guard", "general")],
    "budget": {"forward_passes": 60000, "iterations": 3},
    "ship_as": "one rank-1 term on one down_proj, which fits a rank-1 LoRA adapter",
}
(out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
print(json.dumps({name: len(data) for name, data in files.items()}))
