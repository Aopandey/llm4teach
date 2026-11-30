"""No-LLM control teacher: every description gets a uniform distribution over the plans the LLM
could have proposed (explore / get each seen key / open each seen door / drop). Same options, no LLM,
so comparing it with the LLM teachers isolates what the LLM's *choice* contributes.

    .venv/Scripts/python.exe scripts/make_random_teacher.py
    -> results/teacher_cache/random/<task>_sample.json   (train with --teacher random)
"""

import json
from pathlib import Path

from llm4teach.envs import TASKS
from llm4teach.teacher import candidate_plans
from llm4teach.text.describe import all_descriptions

out = Path(__file__).resolve().parents[1] / "results" / "teacher_cache" / "random"
out.mkdir(parents=True, exist_ok=True)
for task in TASKS:
    cache = {}
    for text, names, held in all_descriptions(task):
        plans = candidate_plans({n: (0, 0) for n in names}, held)
        cache[text] = {"probs": {p: 1 / len(plans) for p in plans}, "raw": []}
    (out / f"{task}_sample.json").write_text(json.dumps(cache, indent=1))
    print(f"{task}: {len(cache)} descriptions")
