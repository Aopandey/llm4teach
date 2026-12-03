"""Pre-compute the Qwen3-8B teacher's answers for Habitat Nav&Pick (run on a machine with the LLM + GPU).

The cluster's Habitat env then only reads results/teacher_cache/Qwen3-8B/NavPick_sample.json.
    .venv/Scripts/python.exe scripts/build_navpick_cache.py
"""

from pathlib import Path

import torch

from llm4teach.teacher import LLMTeacher
from llm4teach.teacher.llm import HFChatLLM

DESCRIPTIONS = [f"Agent is {where} <object>, holds {holds}."  # must match describe() in habitat_navpick.py
                for where in ("far from", "next to") for holds in ("<nothing>", "<object>")]

torch.manual_seed(0)
cache = Path(__file__).resolve().parents[1] / "results" / "teacher_cache" / "Qwen3-8B" / "NavPick_sample.json"
teacher = LLMTeacher("NavPick", HFChatLLM("Qwen/Qwen3-8B", load_in_4bit=True), method="sample", cache_path=cache)
for text in DESCRIPTIONS:
    print(text, "->", teacher.plan_distribution(text, {"object": (0, 0)}, None))
