"""Teacher logic with a fake LLM (no GPU needed)."""

import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

from llm4teach.options import DONE, PICKUP, Explore, GoTo
from llm4teach.options.astar import FORWARD
from llm4teach.teacher import LLMTeacher, candidate_plans, extract_plan, plan_to_options
from llm4teach.teacher.parse import NOOP
from test_options import make_view


class FakeLLM:
    """Returns canned answers; records how often it is called."""

    def __init__(self, answers, scores=None):
        self.answers, self.scores, self.calls = answers, scores, 0

    def chat_prompt(self, system, user):
        return f"{system}\n{user}\n"

    def sample(self, prompt, n):
        self.calls += 1
        return [self.answers[i % len(self.answers)] for i in range(n)]

    def greedy(self, prompt):
        self.calls += 1
        return "1. sees key\n2. get it\n3. Action: {go to <key>, pick up <key>}"

    def logprobs(self, prompt, continuations):
        assert prompt.endswith("Action: {")
        return self.scores[: len(continuations)]


def test_extract_plan():
    assert extract_plan("blah\n3. Action: {Go to <key>,  pick up <key>}") == "go to <key>, pick up <key>"
    assert extract_plan("Actions: {explore} ... Action: {open <door>}") == "open <door>"  # last one wins
    assert extract_plan("I would explore the room.") is None
    assert extract_plan("3. **Action**: {go to <blue key>, pick up <blue key>}") == "go to <blue key>, pick up <blue key>"


def test_plan_to_options_grounds_objects():
    coords = {"blue key": (2, 1), "red key": (4, 4), "blue door": (0, 3)}
    opts = plan_to_options("go to <blue key>, pick up <blue key>", coords)
    assert opts[0] == GoTo((2, 1)) and opts[1].action == PICKUP
    assert plan_to_options("explore", coords) == [Explore()]
    assert plan_to_options("go to <green key>", coords) == [NOOP]  # never seen -> no-op
    assert plan_to_options("go to <key>", coords) == [NOOP]  # ambiguous: two keys
    assert plan_to_options("go to <key>", {"key": (1, 1)}) == [GoTo((1, 1))]
    assert plan_to_options("dance", coords) == [NOOP]


def test_soft_teacher_mixes_plans_and_caches(tmp_path):
    # 7 answers say "go to key, pick up", 3 say "explore"  ->  0.7 / 0.3 over plans.
    answers = ["3. Action: {go to <key>, pick up <key>}"] * 7 + ["3. Action: {explore}"] * 3
    llm = FakeLLM(answers)
    view = make_view(["######", "#..k.#", "#....#", "######"], agent=(1, 1), direction=0)
    teacher = LLMTeacher("SimpleDoorKey", llm, method="sample", cache_path=tmp_path / "c.json")
    dist = teacher(view.image)
    # go-to-key from (1,1) facing east -> forward (0.7); room fully seen, so explore is done -> no-op (0.3)
    expected = np.zeros(7)
    expected[FORWARD], expected[DONE] = 0.7, 0.3
    assert np.allclose(dist, expected)
    teacher(view.image)
    assert llm.calls == 1  # second call served from cache
    reloaded = LLMTeacher("SimpleDoorKey", llm=None, cache_path=tmp_path / "c.json")
    assert np.allclose(reloaded(view.image), dist)  # cache on disk works without an LLM


def test_unparsable_answers_become_noop():
    llm = FakeLLM(["I am not sure."])
    view = make_view(["#####", "#...#", "#####"])
    dist = LLMTeacher("SimpleDoorKey", llm)(view.image)
    assert dist[DONE] == 1.0


def test_hard_teacher_is_one_hot():
    answers = ["Action: {explore}", "Action: {go to <key>, pick up <key>}"]
    view = make_view(["######", "#..k?#", "######"], agent=(1, 1), direction=0)
    dist = LLMTeacher("SimpleDoorKey", FakeLLM(answers), method="hard")(view.image)
    assert dist.max() == 1.0  # commits to one plan per call


def test_logits_teacher_softmaxes_candidates():
    view = make_view(["#####", "#.kd#", "#####"], agent=(1, 1), direction=0)
    coords = {"key": (2, 1), "door": (3, 1)}
    plans = candidate_plans(coords, None)
    assert plans == ["explore", "go to <key>, pick up <key>", "go to <door>, open <door>"]
    llm = FakeLLM([], scores=[np.log(0.2), np.log(0.6), np.log(0.2)])
    teacher = LLMTeacher("SimpleDoorKey", llm, method="logits")
    teacher(view.image)
    probs = next(iter(teacher.cache.values()))["probs"]
    assert np.isclose(probs["go to <key>, pick up <key>"], 0.6)


def test_colored_holding_name():
    held = make_view(["#####", "#.kd#", "#####"], carrying=(OBJECT_TO_IDX["key"], COLOR_TO_IDX["blue"], 0))
    llm = FakeLLM(["Action: {drop <blue key>}"])
    teacher = LLMTeacher("ColoredDoorKey", llm)
    teacher(held.image)
    text = next(iter(teacher.cache))
    assert text == "Agent sees <red key>, <red door>, holds <blue key>."


def test_all_descriptions_covers_every_reachable_state():
    import numpy as np
    from llm4teach.envs import TASKS, make_env
    from llm4teach.obs import ObsView
    from llm4teach.text import describe
    from llm4teach.text.describe import all_descriptions

    counts = {"SimpleDoorKey": 6, "ColoredDoorKey": 18, "LavaDoorKey": 6, "DivergedDoorKey": 9, "KeyCorridor": 12}
    rng = np.random.default_rng(0)
    for task in TASKS:
        known = {text for text, _, _ in all_descriptions(task)}
        assert len(known) == counts[task]
        for seed in range(40):  # random play (incl. pickup/drop) visits many states
            env = make_env(task)
            obs, _ = env.reset(seed=seed)
            for _ in range(150):
                assert describe(ObsView(obs["image"]), task)[0] in known
                obs, _, term, trunc, _ = env.step(int(rng.integers(0, 6)))
                if term or trunc:
                    break
