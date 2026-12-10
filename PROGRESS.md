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

**Update (Nov 16): every possible description is now pre-cached.** `all_descriptions()` in [describe.py](llm4teach/text/describe.py) lists all of them:

| Task | Possible descriptions |
|---|---|
| SimpleDoorKey | 6 |
| ColoredDoorKey | 18 |
| LavaDoorKey | 6 |
| DivergedDoorKey | 9 |

The eval script asks the LLM about all of them, so training never needs the LLM or the GPU. That is also proof of the critique point: the "LLM teacher" is a lookup table with at most 18 rows.

**Not done yet**
- **The `logits` and `hard` methods** are implemented and unit-tested, but not yet run on the real models. They're needed for the Fig. 4 ablation in Phase 4.
- **The 8B model runs in 4-bit** to fit in 10 GB. 1.7B and 4B run at full precision (bf16).

---

## Phase 3: Student training (Nov 16–29) ✅

> **Done on Nov 29.**
> - **Your code:** you implemented `ppo_loss`, `distill_loss` and `lambda_schedule`. All 109 tests pass.
> - **Cluster setup:** Explorer is set up. The repo is cloned with a read-only deploy key into `/projects/privAI/pandey.av/LLM4Teach`, and the Python 3.13.5 venv was built on a compute node. The login node kills heavy installs.
> - **Smoke job on Explorer:** LLM4Teach on SimpleDoorKey reached 0.80 eval success at iteration 150, in 9.6 minutes.
> - **Speed:** a training iteration is about 50% playing episodes and about 50% network update. With 4 CPUs, the update runs about 2.2× faster and a whole iteration about 30% faster. A GPU doesn't help this loop.

**What was done**
- **The student network** ([llm4teach/rl/model.py](llm4teach/rl/model.py)): the same architecture as the authors' network.
- **Collecting experience** ([llm4teach/rl/rollout.py](llm4teach/rl/rollout.py)):
  - It plays at least 10 episodes per iteration.
  - At every step it records the student's action, probability and value, and the teacher's advice π_T(·|s).
  - It turns rewards into discounted returns and normalized advantages, the same way the authors do. They don't actually use GAE.
- **The Hierarchical RL baseline** ([llm4teach/options/hrl.py](llm4teach/options/hrl.py)): the agent picks one of 6 options instead of a primitive move.
- **The training loop** ([scripts/train.py](scripts/train.py)): paper Algorithm 1 with Table 1 hyperparameters, running `baseline`, `llm4teach` or `hrl`.
- **Your files**, stubs with the math in docstrings plus 19 tests with hand-worked answers:
  - [llm4teach/rl/ppo.py](llm4teach/rl/ppo.py): `ppo_loss`
  - [llm4teach/rl/distill.py](llm4teach/rl/distill.py): `distill_loss` and `lambda_schedule`
  - [tests/test_your_code.py](tests/test_your_code.py)

**How it was verified without touching your files**
- Claude kept a private answer key outside the repo.
- With it, all 19 of your tests pass. With your blank stubs, all 19 fail, as they should.
- With the answer key, a smoke run of LLM4Teach (SimpleDoorKey, Qwen3-8B teacher) went from **0% to 90% eval success in 150 iterations (about 6 minutes)**. So the pipeline works end to end.

**YOUR TURN**
1. Open [llm4teach/rl/ppo.py](llm4teach/rl/ppo.py) and replace `raise NotImplementedError` with the PPO loss. The docstring gives every formula.
2. Do the same for both functions in [llm4teach/rl/distill.py](llm4teach/rl/distill.py).
3. Check: `.venv/Scripts/python.exe -m pytest tests/test_your_code.py -v`. Each test's comments show the expected number worked out by hand.
4. Run it for real: `.venv/Scripts/python.exe scripts/train.py --task SimpleDoorKey --method llm4teach --teacher Qwen3-8B --iters 151 --eval-every 25`. Eval success should climb toward about 90%.

**Compute note:** a run where the agent keeps failing takes about 2 seconds per iteration on one core, so a 20k-iteration baseline takes about 12 hours. The full experiment grid (Phase 4) should run on the **HPC cluster**, with many seeds in parallel.

---

## Phase 4: Main experiment grid (Nov 29) 🔄 running on Explorer

**What's running:** Slurm job **12241401**, 36 runs on the `short` partition under account `r.venkatesaramani`, each with 4 CPUs and 6 GB of memory:
- **Tasks:** the 4 DoorKey tasks.
- **Methods:** Baseline RL, Hierarchical RL, and LLM4Teach with the Qwen3-8B teacher.
- **Seeds:** 3 per combination.
- **Iterations:** as in the paper, 10k for SimpleDoorKey and 20k for the others.

The slowest runs should take about 13–18 hours.

**Files:** [scripts/slurm/grid_main.sbatch](scripts/slurm/grid_main.sbatch). On Explorer, logs are in `logs/llm4teach-grid-12241401_<n>.out` and results in `results/runs/<task>/<method>/seed<n>/log.csv`.

**Check progress (Explorer shell)**
```bash
squeue -u $USER | head
ls results/runs/*/*/seed*/log.csv | wc -l
tail -1 results/runs/SimpleDoorKey/llm4teach_Qwen3-8B_sample/seed0/log.csv
```
- `squeue` shows what's still queued or running.
- `ls ... | wc -l` counts how many of the 36 runs have started writing logs.
- `tail -1` shows the latest evaluation for one run.

---

## Phase 5: Extensions and generalization (Nov 30) 🔄 code ready, waiting to submit

**What was built**
- **KeyCorridor**, the generalization task: MiniGrid's standard KeyCorridorS3R3, with the same memory observation and 3×3 view as the paper's tasks. The task-specific code is in [llm4teach/envs/keycorridor.py](llm4teach/envs/keycorridor.py). To support it:
  - **Closed but unlocked doors** count as walkable. The go-to and explore skills open them on the way (`_first_action` in [options.py](llm4teach/options/options.py)).
  - **`DropNearby`** turns toward a free cell before dropping, as the paper's App. A.4 describes. It's used only in KeyCorridor, where the agent must drop the key next to the ball.
  - **The description** lists the key, the ball and the *locked* door, giving 12 possible descriptions. The prompt is adapted to "pick up the ball" ([prompts.py](llm4teach/teacher/prompts.py)).
  - **The perfect planner solves KeyCorridor 100% of the time, in 31 steps** (1000 episodes). The DoorKey rows of `results/phase1_oracle.csv` are **byte-identical** to before, so the runs already on the cluster are unaffected.
- **No-LLM control:** [scripts/make_random_teacher.py](scripts/make_random_teacher.py). The "teacher" picks uniformly among the same plans the LLM could propose. Train with `--teacher random`.
- **Confidence-weighted distillation**, our improvement: `--confidence-weighting` in [scripts/train.py](scripts/train.py). Each state's KL is weighted by `w = 1 − H(π_T)/log|A|`, the teacher's confidence over the 7 actions. This uses the `weights` argument of your `distill_loss`.
- **Hard and logits instructions** (paper Fig. 4): `--teacher-method hard` reuses the sampled answers but commits to one plan per call, and `--teacher-method logits` uses token-probability scores.
- **The job list:** [scripts/slurm/extension_runs.txt](scripts/slurm/extension_runs.txt), one line per run, run by [scripts/slurm/grid_extensions.sbatch](scripts/slurm/grid_extensions.sbatch). It has 87 runs of 5000 iterations each:

  | Lines | Experiment | Runs |
  |---|---|---|
  | 1–36 | Teacher size (1.7B, 4B) and the random teacher, 4 DoorKey tasks × 3 seeds | 36 |
  | 37–45 | KeyCorridor: baseline, HRL, LLM4Teach (8B) × 3 seeds | 9 |
  | 46–81 | Confidence weighting × 3 teacher sizes × 4 tasks × 3 seeds | 36 |
  | 82–87 | Hard vs logits teacher on DivergedDoorKey × 3 seeds | 6 |

**New "LLM solely" results (Nov 30)**

| Teacher | KeyCorridor | DivergedDoorKey, logits method |
|---|---|---|
| Qwen3-1.7B | 0% | n/a |
| Qwen3-4B | 0% | n/a |
| Qwen3-8B | **0%** | **100%** (return 0.61) |

- **KeyCorridor, 0% even with 8B.** The perfect planner solves it 100% of the time with the same skills, so this is an LLM failure. The LLM **never proposes dropping the key**:
  - Holding the key and seeing the ball, it plans "go to <ball>, pick up <ball>", which fails because its hand is full.
  - Holding the key and seeing nothing, it plans "go to <door>" for a door it can't see.

  These are "inconsistent policies" in a new task. The question for the student: can RL learn the drop step the teacher never suggests?
- **The logits teacher on DivergedDoorKey beats sampling:** 100% vs 66% success. Its plan probabilities come from token scores over a fixed candidate list, so it can't propose malformed plans.

**First finished main-grid run:** SimpleDoorKey, LLM4Teach (8B), seed 0, after 10k iterations (about 2 hours on Explorer): **100% eval success, return 0.88.** The paper reports 96.4% and 0.81.

## Phase 6: Habitat Tier 1, Nav&Pick (Dec 2–3) 🔄 install done, evaluation job ready

- **Install:** job 12351815 completed. The headless V100 smoke test ran RearrangePick at **70 steps/sec**.
- **Missing-navmesh warnings** (`v3_sc4_staging_05..20` and others): the scene dataset lists `.navmesh` files that weren't downloaded. The pick task never reads them, because `RearrangeSim` rebuilds the navmesh from the scene each time it loads one (`_recompute_navmesh`, habitat-lab v0.3.3). The check below confirms the rebuilt navmesh in every evaluation scene.
- **Files to open:**
  - [scripts/habitat_navpick.py](scripts/habitat_navpick.py): task, scripted options, navmesh check, evaluation.
  - [scripts/slurm/habitat_navpick.sbatch](scripts/slurm/habitat_navpick.sbatch).
  - [tests/test_habitat_navpick_logic.py](tests/test_habitat_navpick_logic.py): fake simulator, 9 tests.
- **The job, in order, on the same 50 fixed episodes** (each episode is reset with its own seed, so every mode gets the same target and spawn):
  1. `check`: for each episode, verify the navmesh loaded, is non-empty, and has a path to within 1.2 m of the object. Then run a scripted navigate+pick smoke test on the first episode of 5 scenes. **If either fails, the job stops here.**
  2. `scripted`: the options alone, no LLM (upper bound).
  3. `teacher`: Qwen3-8B acting alone, using its cached answers.
- **Habitat RL training (Tier 2): on hold.**

**Check job 12369270 (Dec 3): navmesh OK, smoke test 0/5.**
- **Navmesh:** OK in every scene checked.
- **Arm never at rest:** in 4 episodes the robot reached and grasped the object, but `pick_success` never fired. The arm starts 0.17–0.34 m from `desired_resting_position` (habitat adds 0.1 rad of noise to each arm joint at reset), and our pick never moved the arm.
- **Episode 35555** ended at step 2, before grasping.

**Fixes (Dec 3):**
- **`pick` is now multi-step:**
  - It grasps once.
  - Then, while holding, each step it drives the task's own arm controller (`arm_action`, at most 0.0125 rad per joint per step, grip kept on) toward the resting position.
  - The step direction comes from the simulator's own end-effector Jacobian (each arm joint nudged, then restored before physics runs). `pick_success` is unchanged.
- **Descriptions now say what the robot holds**, e.g. "next to <object>, holds <object>". The trace prints the description from before the step and the holding state after it.
- **Every episode logs why it ended:** `force_terminate`, robot force, collisions and hold-constraint status on the last step.
- **The job runs the check only** (the same 5 smoke episodes) unless submitted with `eval`.

**Qwen3-8B in the holding state:** all 10 answers amount to no action, because the prompt says "pick up the object" and nothing about the arm. Re-planning every step would therefore stop the pick halfway.
- **Fix (Dec 3):** once pick has grasped, it keeps control until the arm is back at rest. Only then is the next plan requested (call-and-return), in both modes. The prompt is unchanged.
- **In the trace,** these steps show `plan='(pick running, no new plan)'`.
- This deviation is recorded in [PLAN.md](PLAN.md) section 9.

**Check job 12371325 (Dec 3): smoke test 4/5.**
- **Episode 35555** (v3_sc0_staging_11) ended at step 2, before grasping: `force_terminate=True`, instant force about 2.45e9, `robot_collisions` all 0.
  - The force limit isn't a robot-only measure. With `count_obj_collisions` on (the default), `RobotForce` takes the largest normal force over *every* contact in the scene. So the spike says what stopped the episode, but not that the robot caused it.
  - **Next:** `--mode diagnose` replays 35555 from its exact reset four ways (as in the smoke test, no turning, 0.083 m steps, standing still). Each step it logs the base movement and rotation, the forces, and the 3 largest contacts with both bodies named. The force limit and `pick_success` are unchanged.
- **The 4 successes ran to t=300:** `habitat.Env` doesn't apply `end_on_success` (only habitat's RL wrapper does). The loop now stops at the first `pick_success`, so step counts and returns are real. The criterion is unchanged.

**Replay job 12371746 (Dec 3): the spike isn't caused by the robot.**
- All four variants, **including standing still**, end at step 2 with an instant force of about 2.45e9. The contact is between `frl_apartment_indoor_plant_02` and the `drawer_topL` link of `chestOfDrawers_01`. The two already overlap by 2.5 cm at reset. The robot is in none of the large contacts, and `robot_collisions` stays at 0.
- **Spawn caveat:** only the first variant started from the evaluation's spawn (5.22 m). The others started at 2.87 m, because their resets didn't reload the scene. The spawn depends on whether a reset reloads the scene; every mode resets in the same order, so the evaluation stays consistent.
- **Next job** (`diagnose 35555`):
  - The replay now resets the preceding evaluation episode before each variant, and checks the start against the check run's 5.22 m. This verifies the stationary failure from the original spawn.
  - Then a stand-still screen of all 50 episodes lists every episode that the force limit ends with the robot never moving.
- **Accounting:** to be decided before the eval. See the proposal in the chat.

**Replay job 12372905 (Dec 3): 35555 confirmed from its original 5.22 m spawn.** Standing still, the plant–drawer contact reaches 2.45e9 at step 2 and triggers `force_terminate`. Robot collisions are 0.

**Accounting decided before the eval** (details in PLAN.md section 9):
- **One frozen list** of confirmed early simulator faults, in `scripts/slurm/navpick_sim_faults.json`. An episode qualifies if, standing still, it hits `force_terminate` within 5 steps and the robot isn't in the triggering contact.
- **Scores:** the headline is success over all 50; a second score excludes the listed faults.
- **Smoke test:** a listed episode is replaced by the next valid one in the same scene.
- **Still to do:** freeze the list from the 50-episode screen, then check, then eval.

**Screen job 12372905 (Dec 3): 1/50 flagged.** Only 35555 (v3_sc0_staging_11, step 2, plant–drawer contact, no robot contact) ends by `force_terminate` with the robot standing still. You confirmed it as the sole exclusion, and it's frozen in [scripts/slurm/navpick_sim_faults.json](scripts/slurm/navpick_sim_faults.json). **Next:** the check-only job, then the eval once it prints `CHECK PASSED`.

### Habitat Tier 1 result (eval job 12373170, Dec 3)

The check passed first: 5/5 smoke episodes, `CHECK PASSED`. Then both modes ran on the same 50 fixed episodes (seed 0), with 35555 as the only frozen simulator fault.

| Mode | Success, all 50 (headline) | Excluding fault 35555 | Mean steps | Mean return |
|---|---|---|---|---|
| Scripted options (no LLM) | 27/50 = **54.0%** | 27/49 = 55.1% | 87.6 | 4.985 |
| Qwen3-8B acting alone | 27/50 = **54.0%** | 27/49 = 55.1% | 87.6 | 4.985 |

- **Per-episode comparison: confirmed** (compute-node job 12373581, run on the CSVs and log of job 12373170). The two modes match on every recorded field (spawn distance, fault flag, success, steps, return) and on the end reason, in all 50 paired episodes. (The first attempt, on the login node, was `Killed` before printing anything.)
- **Why the scores match:** in every state the teacher can reach, its cached answer is one plan with probability 1.0 (10/10 samples), and it selects the same option as the scripted plan:
  - **Far, holding nothing:** "navigate, pick", exactly the scripted plan.
  - **Next to the object, holding nothing:** "pick". The scripted plan's navigate stops first at the same 1.2 m, so it also picks.
  - **Holding the object:** never asked, because the running pick finishes first.

  With identical resets and deterministic physics, the two runs were expected to match, and they do on every recorded field. So Qwen matched the scripted policy using the shared skills, and that's by construction. It shows the 8B teacher picks the right option in both decision states. It can't separate the LLM from the scripted controller: the 54% is the ceiling of the scripted skills.
- **Failure breakdown: confirmed** (job 12373581). It's the same in both modes:

  | End reason | Scripted | Qwen3-8B |
  |---|---|---|
  | Success | 27 | 27 |
  | Force-limit termination | 12 | 12 |
  | Timed out empty-handed | 11 | 11 |
  | **Total** | **50** | **50** |

  - **Force-limit terminations:** 35555, the sole frozen simulator fault, is necessarily one of the 12: every replay of it, moving or standing still, ended by `force_terminate` at step 2. Excluding it leaves 27 successes, 11 force-limit terminations and 11 empty-handed timeouts out of 49. The other 11 didn't happen with the robot standing still (the screen flagged only 35555), so they depend on the robot's motion. Their cause hasn't been diagnosed.
  - **"Timed out empty-handed":** the log records holding status only at the final step, so this says nothing about earlier grasps.
- **Habitat RL training (Tier 2): still on hold.**

## MiniGrid main grid at lr 3e-4 (jobs 12371683 + 12400443, Dec 3–4) ✅ 36/36 done

- **Lines 3–4 failed** (SimpleDoorKey, HRL, seeds 0 and 1). Both were `SIGKILL`ed on node c3028 in the same second, after 3:13:56, at about 1.5 GB of the 6 GB requested. The cause is unconfirmed; two tasks on one node dying together suggests a node event rather than memory.
- **Recovery:** the partial results are backed up, and both seeds were resubmitted with the original settings, excluding c3028.
  - Each retry starts a fresh `log.csv` (`train.py` writes it with `"w"`).
  - `model.pt` is saved only at the end, so `summarize.py` leaves these two runs out until the retries finish.
- **Complete (Dec 4):** retry job 12400443 finished both seeds. The exported archive holds 36 runs (4 tasks × 3 methods × 3 seeds), each at iteration 9999 with a DONE marker. They are in `results/runs/<task>/<method>_lr3e-4/`; the lr 1e-3 runs are untouched.
- **Outputs:**
  - `results/summary/fig3_lr3e-4.png`: Figure 3 style (return and success vs env steps, mean ± 1 std over 3 seeds, teacher removal marked). **This is the talk's Figure 3.**
  - `results/summary/table3_lr.md` (and `.csv`, from `scripts/table3_lr.py`): lr 1e-3 vs lr 3e-4 at a matched env-step budget per task, each run's end of training next to the paper's Table 3, per-seed success around teacher removal, and the evaluation-setup differences.
  - `comparisons.csv` and `final_performance.csv` gained rows only; all eight existing figures regenerate byte-identical.
- **Results (end of training, mean over 3 seeds; paper in brackets):**

  | Task | LLM4Teach 1e-3 | LLM4Teach 3e-4 | HRL 1e-3 | HRL 3e-4 | PPO 1e-3 / 3e-4 |
  |---|---|---|---|---|---|
  | SimpleDoorKey | 96% | **96%** (96.4%) | 99% | 99% (96.0%) | 7% / 4% (10.1%) |
  | ColoredDoorKey | 6% | **96%** (94.0%) | 46% | **93%** (95.8%) | 7% / 2% (6.6%) |
  | LavaDoorKey | 1% | **91%** (90.9%) | 61% | 61% (85.1%) | 1% / 1% (5.0%) |
  | DivergedDoorKey | 1% | **95%** (93.1%) | 11% | 0% (98.0%) | 0% / 0% (1.9%) |

  - **After teacher removal:** at lr 1e-3, all 9 Colored/Lava/Diverged seeds fall to 0% and end at 0–7%. At lr 3e-4, none collapses (worst drop 15 points), and all 9 end at 88–100%, above the Qwen3-8B teacher acting alone (28% / 73% / 66%).
  - **Baselines:** the lower rate helped HRL only on ColoredDoorKey (46% → 93%, with 7.5–10.8M env steps instead of 22–27.5M). PPO stays near 0% at both rates, as in the paper.
  - **Training length:** the lr 1e-3 grid ran 10k iterations on SimpleDoorKey and 20k on the other three (the paper's protocol); the lr 3e-4 re-run ran 10k on all four. The learning-rate comparison therefore uses matched env-step budgets (`table3_lr.md`); the end-of-run values above are each run's own last 10 evaluations.
  - **Remaining gaps to the paper:** HRL on LavaDoorKey (61% vs 85.1%) and DivergedDoorKey (0–11% vs 98%). The cause is not diagnosed. Run length alone doesn't explain it: HRL at lr 1e-3 ran the full 20k iterations on both tasks and still ended at 61% and 11%.
  - **Correction (Dec 4):** an earlier note said our LavaDoorKey options avoid lava. They don't: as in the authors' code, the teacher's and HRL's options treat lava as walkable (a perfect planner over them gets 75.2%). Only the Phase 1 oracle row used lava-aware options. `table3_lr.md` is fixed.

## Seminar deck (Dec 4–10) ✅ final

- **Final deck (Dec 10):** [slides/LLM4Teach_seminar.pptx](slides/LLM4Teach_seminar.pptx) is your revised 18-slide version with your speaker notes (11 main slides, 7 backup). The README now points reviewers to it, to the final figure and table, and to the Habitat result, and answers the architecture question.
- **First draft:** [slides/build_deck.js](slides/build_deck.js) (pptxgenjs) built the 28-slide draft described below. It now writes `slides/LLM4Teach_seminar_draft.pptx`, so it can't overwrite the final deck.
- **Timing:** the scripts total about 1,800 words, 13:55 at 130 words per minute, under the 15-minute limit. Intro 1:30, related work 1:20, problem 2:20, method 2:15, results 4:30, critical evaluation and conclusions 2:00. Results get the extra time because they carry 3 of the 10 rubric points.
- **Checks:** passes the pptx skill's validator; every slide was rendered through PowerPoint and inspected.
- **Speaker notes:** in PowerPoint's Notes pane under each slide (View → Notes) and in Presenter View during the show; each script is split into paragraphs, and the file opens with the notes pane at a quarter of the window.
- **Dec 8:** your name is on slide 1; slide 8's dimmed return row stays.
- **Date confirmed:** the talk is Wednesday, Dec 9, 2026; slide 1 says "December 9, 2026".
