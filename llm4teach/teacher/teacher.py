"""The LLM teacher, paper Eq. (1):   pi_T(a|s) = sum_k Pr_LLM(k | c(s)) * pi_k(a|s)

For a state s:
  1. describe it as text c(s)                      (llm4teach.text.describe)
  2. ask the LLM which plan to follow -> a probability for each plan  (cached per c(s))
  3. run each plan's options on s to get its one primitive action      (llm4teach.options)
  4. add up the plan probabilities per action  ->  a distribution over the 7 actions

Ways to get Pr_LLM (paper section 3.2 and the Fig. 4 ablation):
  * "sample": ask n times, use the answer frequencies (self-consistency).
  * "logits": greedy CoT up to "Action: {", then score each candidate plan's tokens; softmax.
  * "hard":   like "sample", but each call commits to a single plan drawn from those frequencies
              (deterministic instruction, the paper's "Hard" baseline).
Because c(s) is templated, there are few distinct descriptions; every LLM answer is cached on
disk (with the raw responses, for error analysis) so training never waits on the LLM twice.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ..obs import ObsView
from ..options import Drop, DropNearby, execute_plan
from ..text import describe
from .parse import extract_plan, plan_to_options
from .prompts import system_prompt

N_ACTIONS = 7


def candidate_plans(coords: dict[str, tuple[int, int]], holding: str | None) -> list[str]:
    """Plans scored by the logits method: one per sensible use of each seen object."""
    plans = ["explore"]
    for name in coords:
        if "key" in name or name == "ball":
            plans.append(f"go to <{name}>, pick up <{name}>")
        elif "door" in name:
            plans.append(f"go to <{name}>, open <{name}>")
    if holding:
        plans.append(f"drop <{holding}>")
    return plans


class LLMTeacher:
    def __init__(self, task: str, llm=None, method: str = "sample", n_samples: int = 10,
                 cache_path: str | Path | None = None, lava_passable: bool = True, seed: int = 0):
        assert method in ("sample", "logits", "hard")
        self.task, self.llm, self.method, self.n_samples = task, llm, method, n_samples
        self.lava_passable = lava_passable
        self.rng = np.random.default_rng(seed)
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text())
            if method != "logits":  # re-parse stored answers so parser fixes apply without new LLM calls
                for entry in self.cache.values():
                    if entry["raw"]:  # hand-made caches (the random-teacher control) have no raw answers
                        entry["probs"] = self._frequencies(entry["raw"])
        self.llm_calls = 0

    @staticmethod
    def _frequencies(responses: list[str]) -> dict[str, float]:
        counts = Counter(extract_plan(r) or "<unparsable>" for r in responses)
        return {p: c / len(responses) for p, c in counts.items()}

    # ----- step 2: the LLM's plan distribution for a description -------------------------
    def plan_distribution(self, text: str, coords, holding) -> dict[str, float]:
        if text not in self.cache:
            if self.llm is None:
                raise KeyError(f"description not in cache and no LLM loaded: {text!r}")
            self.cache[text] = self._query(text, coords, holding)
            self.llm_calls += 1
            self.save()
        return self.cache[text]["probs"]

    def _query(self, text, coords, holding) -> dict:
        prompt = self.llm.chat_prompt(system_prompt(self.task), text)
        if self.method == "logits":
            cot = self.llm.greedy(prompt)
            cut = cot.lower().rfind("action:")
            prefix = (cot[:cut] if cut >= 0 else cot.rstrip() + "\n3. ") + "Action: {"
            plans = candidate_plans(coords, holding)
            scores = self.llm.logprobs(prompt + prefix, [p + "}" for p in plans])
            top = max(scores)
            weights = [math.exp(s - top) for s in scores]
            total = sum(weights)
            return {"probs": {p: w / total for p, w in zip(plans, weights)}, "raw": [cot]}
        responses = self.llm.sample(prompt, self.n_samples)
        return {"probs": self._frequencies(responses), "raw": responses}

    def save(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))

    # ----- steps 1-4: the teacher's action distribution ---------------------------------
    def __call__(self, image: np.ndarray) -> np.ndarray:
        view = ObsView(image)
        text, coords = describe(view, self.task)
        holding = None
        if view.carrying is not None:
            holding = f"{view.carrying.color} {view.carrying.type}" if self.task == "ColoredDoorKey" else view.carrying.type
        probs = self.plan_distribution(text, coords, holding)
        if self.method == "hard":
            plans = list(probs)
            probs = {plans[self.rng.choice(len(plans), p=list(probs.values()))]: 1.0}
        dist = np.zeros(N_ACTIONS)
        for plan, p in probs.items():
            drop = DropNearby() if self.task == "KeyCorridor" else Drop
            options = plan_to_options(plan, coords, self.lava_passable, drop) if plan != "<unparsable>" else []
            dist[execute_plan(options, view)] += p
        return dist / dist.sum()
