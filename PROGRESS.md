# Progress Log

There is one section per phase. Each section covers what was built, **which files to open (in reading order)**, how to run it, the results, and decisions you should know about.

The overall plan is in [PLAN.md](PLAN.md). This file records what actually happened.

---

## Phase 0: Setup (Nov 9) ✅

**What was done**
- **Environment:** a Python 3.12 virtual environment in `.venv/`, with PyTorch 2.11 (CUDA 12.8), gymnasium, minigrid, transformers and bitsandbytes.
- **Repos:** a local git repo and a private GitHub repo, https://github.com/Aopandey/llm4teach.

**Files to open**
1. [README.md](README.md): setup commands.
2. [requirements.txt](requirements.txt): pinned library versions.
3. [scripts/check_setup.py](scripts/check_setup.py): checks that the GPU and MiniGrid work.

**Run it:** `.venv/Scripts/python.exe scripts/check_setup.py`

---

## Phase 1: Environments, scene descriptions, options (Nov 9) ✅

**What was done**
- **Environments:** rebuilt the paper's 4 MiniGrid tasks from the authors' released specs.
- **Memory observation:** the agent "sees" everything it has seen so far, not just its 3×3 view.
- **Scene descriptions:** the text c(s) sent to the LLM, e.g. `Agent sees <key>, <door>, holds <nothing>.`
- **Options:** A* search plus the 5 options: explore, go to, pickup, drop, open.
- **Oracle check:** a scripted *perfect* planner over the options, to check that every task is solvable.

**Files to open (in this order)**
1. [llm4teach/envs/history.py](llm4teach/envs/history.py): the memory-map observation (`_update_seen`, `gen_obs`).
2. [llm4teach/envs/doorkey.py](llm4teach/envs/doorkey.py): the 4 tasks. Each `_build` method is one task layout.
3. [llm4teach/obs.py](llm4teach/obs.py): `ObsView`, which reads an observation (agent position, what it holds, seen objects).
4. [llm4teach/text/describe.py](llm4teach/text/describe.py): c(s), the text the LLM receives.
5. [llm4teach/options/astar.py](llm4teach/options/astar.py): A* over (x, y, direction). This is course material and good viva prep.
6. [llm4teach/options/options.py](llm4teach/options/options.py): the 5 options and `execute_plan`.
7. [llm4teach/options/oracle.py](llm4teach/options/oracle.py): the perfect planner, which is not part of the paper.
8. [tests/test_envs.py](tests/test_envs.py), [tests/test_options.py](tests/test_options.py): what we check.

**Run it**
- `.venv/Scripts/python.exe scripts/run_oracle.py --episodes 1000`
- `.venv/Scripts/python.exe -m pytest -q`

**Results** ([results/phase1_oracle.csv](results/phase1_oracle.csv); pictures in [results/figures/phase1/](results/figures/phase1/))

| Task | Oracle success | Return | Steps |
|---|---|---|---|
| SimpleDoorKey | 100% | 0.88 | 20.2 |
| ColoredDoorKey | 99.8% | 0.85 | 25.6 |
| LavaDoorKey | 100% | 0.88 | 20.4 |
| DivergedDoorKey | 100% | 0.64 | 24.2 |
| LavaDoorKey, lava-walkable skills (as in the authors' code) | **75.2%** | 0.67 | 17.2 |

**Decisions and findings** (details in PLAN.md §8b and §9)
- **DivergedDoorKey setup:** a 10×10 room with a 60-step limit, inferred from the paper's Table 3. The repo's 20×20 room with 150 steps doesn't match the paper's numbers.
- **The released code ships hard-coded LLM answers.** Lava is never described to the LLM, and the skills walk into lava, which caps even a perfect planner at 75%.

---

## Phase 2: LLM teacher (Nov 12) ✅

**What was done**
- **Models:** downloaded Qwen3-1.7B, 4B and 8B from Hugging Face into your user cache folder, not the repo.
- **Teacher:** built π_T (paper Eq. 1). Given a state, it describes the state as text, asks the LLM for a plan, runs the plan's options to get an action, and mixes the actions by the plan probabilities.
- **The paper's three ways to turn LLM output into instructions:**
  - `sample`: ask 10 times and use the answer frequencies. This is the paper's main method.
  - `logits`: score each candidate plan with the model's token probabilities.
  - `hard`: commit to one plan, as in the paper's Fig. 4 baseline.
- **Answer cache:** every LLM answer is stored in `results/teacher_cache/`, including the raw text for error analysis, so training never re-asks the LLM.
- **Baseline script:** "LLM solely" (no student) for comparison with the paper's Table 3 row.

**Files to open (in this order)**
1. [llm4teach/teacher/prompts.py](llm4teach/teacher/prompts.py): the exact prompt, which has the same content as the authors' prompt.
2. [llm4teach/teacher/llm.py](llm4teach/teacher/llm.py): loads Qwen3 and provides `sample`, `greedy` and `logprobs`.
3. [llm4teach/teacher/parse.py](llm4teach/teacher/parse.py): turns "Action: {go to <key>, pick up <key>}" into options. Unknown objects become a no-op.
4. [llm4teach/teacher/teacher.py](llm4teach/teacher/teacher.py): **the core**. `__call__` implements Eq. 1, and `_query` holds the three methods.
5. [tests/test_teacher.py](tests/test_teacher.py): tests that use a fake LLM, so they need no GPU.
6. [scripts/eval_llm_solely.py](scripts/eval_llm_solely.py): the "LLM solely" baseline.

**Run it:** `.venv/Scripts/python.exe scripts/eval_llm_solely.py --model Qwen/Qwen3-1.7B --episodes 500`

**First observations (Qwen3-1.7B)**
- **Speed:** each new description takes about 6 seconds (10 answers), and the model uses 3.4 GB of GPU memory.
- **SimpleDoorKey,** "sees key and door, holds nothing": 6 of 10 answers say "get the key, then open the door" (correct). 4 of 10 say "go open the door" without the key (wrong).
- **ColoredDoorKey,** "sees red key, blue key, blue door": all 10 answers pick up the **red** key, which is wrong. That's a clear small-model failure.

**Bug found and fixed:** Qwen3 writes `**Action**: {...}` with markdown bold, and the first parser missed it. The parser now accepts it. The cache also re-parses the stored raw answers whenever it loads, so a parser fix never needs new LLM calls.

**Results: "LLM solely"** (500 episodes per task, `sample` method). Each cell is success rate with mean return in brackets. CSVs: `results/llm_solely_<model>_sample.csv`.

| Teacher | SimpleDoorKey | ColoredDoorKey | LavaDoorKey | DivergedDoorKey |
|---|---|---|---|---|
| Qwen3-1.7B | 0% | 0% | 0% | 0% |
| Qwen3-4B | 0% | 22.2% (0.19) | 0% | 0% |
| **Qwen3-8B** (4-bit) | **100% (0.82)** | 28.2% (0.21) | 73.4% (0.57) | 66.2% (0.27) |
| *Paper (ChatGLM, ~130B)* | *100% (0.87)* | *46.8% (0.40)* | *54.6% (0.48)* | *37.2% (0.19)* |
| *Perfect planner (Phase 1)* | *100%* | *99.8%* | *100% (75% with lava-walkable skills)* | *100%* |

**Why the small models fail.** The answers are in `results/teacher_cache/<model>/`.
- **Qwen3-1.7B never says "explore".** With nothing in view it answers "go to <door>, open <door>" for a door it hasn't seen. That step can't be carried out, so the agent never moves.
- **Qwen3-4B makes two errors, and every SimpleDoorKey episode hits one of them:**
  1. It sees the door, has no key, and plans "go to <key>" for an unseen key instead of "explore".
  2. It holds the key, sees the door, and answers "open <door>" without "go to <door>". The open action works only when the agent is right next to the door, so it stalls.

  The paper calls these *inconsistent policies*.
- **Qwen3-8B is close to the paper's row,** and **beats it** on LavaDoorKey and DivergedDoorKey. It is weaker on ColoredDoorKey, where it often picks the wrong key color.
- **What this means for the study.** Teacher quality changes sharply between 4B and 8B. The interesting question for Phase 3–5 is whether a student can still learn from the 1.7B and 4B teachers, whose per-state advice is partly right, even though the teachers can't finish a single episode themselves.

**Not done yet**
- **The `logits` and `hard` methods** are implemented and unit-tested, but not yet run on the real models. They're needed for the Fig. 4 ablation in Phase 4.
- **The 8B model runs in 4-bit** to fit in 10 GB. 1.7B and 4B run at full precision (bf16).
