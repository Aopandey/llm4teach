# LLM4Teach re-implementation (CS 5100 research pathway)

This is a from-scratch re-implementation of *Large Language Model as a Policy Teacher for Training Reinforcement Learning Agents* (Zhou et al., IJCAI 2024, [arXiv 2311.13373](https://arxiv.org/abs/2311.13373)). It uses small local LLMs as the teacher.

The scope, decisions, phases and experiment matrix are in [PLAN.md](PLAN.md).

## Where to find things

| What | Where |
|---|---|
| Seminar deck (18 slides, with speaker notes) | [slides/LLM4Teach_seminar.pptx](slides/LLM4Teach_seminar.pptx) |
| Final MiniGrid figure: paper Fig. 3 reproduced at learning rate 3e-4 | [results/summary/fig3_lr3e-4.png](results/summary/fig3_lr3e-4.png) |
| The same figure at the paper's learning rate, 1e-3 | [results/summary/fig3_main.png](results/summary/fig3_main.png) |
| Comparison with the paper's Table 3 (our lr 1e-3 grid, our lr 3e-4 rerun, the paper) | [results/summary/table3_lr.md](results/summary/table3_lr.md) |
| Habitat Tier 1 result | [PROGRESS.md: Habitat Tier 1 result](PROGRESS.md#habitat-tier-1-result-eval-job-12373170-dec-3) |
| Every experiment, decision and deviation, in order | [PROGRESS.md](PROGRESS.md), [PLAN.md](PLAN.md) |

Raw per-run logs (`results/runs/`) are not tracked. `scripts/summarize.py` and `scripts/table3_lr.py` built the figures and tables in `results/summary/` from them.

## Results in brief

**MiniGrid: a partial reproduction.** With Qwen3-8B as the teacher (about 16 times smaller than the paper's 130B ChatGLM-turbo) and learning rate 3e-4, the LLM4Teach student ends at 96 / 96 / 91 / 95% success on SimpleDoorKey / ColoredDoorKey / LavaDoorKey / DivergedDoorKey. The paper reports 96.4 / 94.0 / 90.9 / 93.1%. The student also beats its teacher acting alone on the last three tasks (28 / 73 / 66%). Flat PPO stays near 0%, as in the paper.

- **Learning-rate sensitivity in our implementation:** at the paper's learning rate, 1e-3, the student collapses once the teacher is removed: all 9 seeds on ColoredDoorKey, LavaDoorKey and DivergedDoorKey fall to 0%. At 3e-4 none does. Comparisons between the two rates use matched environment steps.
- **Hierarchical RL is only partly reproduced:** it matches the paper on SimpleDoorKey and ColoredDoorKey (99%, 93%), but not on LavaDoorKey (61% vs 85.1%) or DivergedDoorKey.
- **Unresolved: hierarchical RL on DivergedDoorKey.** It reaches 0% at lr 3e-4 (10k iterations) and 11% at the paper's 1e-3 with 20k iterations, against 98.0% in the paper. A perfect planner over the same skills solves the task, so the skills are not the limit. The cause has not been diagnosed.

Our numbers are the mean of 3 seeds, each scored on its last 100 test episodes. The paper reports asymptotic success over 1000 episodes with no seed variance. `table3_lr.md` lists the other setup differences.

**Habitat Nav&Pick, Tier 1 (approved reduced scope).** The evaluation used 50 fixed episodes with scripted skills: path-planner navigation, a magic grasp, and the arm returned to rest. Qwen3-8B acting alone and the scripted policy matched on all 50 recorded episode outcomes, with 27 successes each. That is 27/50 = 54.0%, or 27/49 = 55.1% excluding one simulator fault frozen before the evaluation. Qwen picks the scripted option in every state it reaches, so 54% is the ceiling of the scripted skills, not a measure of the LLM. Tier 2, RL training in Habitat, was not run.

## Architecture

Custom PPO in PyTorch (no RL library), optimized with Adam. The LLM4Teach student, flat PPO and hierarchical RL all use the same network, [llm4teach/rl/model.py](llm4teach/rl/model.py):

- **Input:** the grid as the agent remembers it, W × H × 4 (10 × 10 × 4 on the DoorKey tasks). Channels 0–2 hold MiniGrid's object, colour and state codes for remembered cells (0 where never seen). Channel 3 holds the agent's direction at its own cell. See [llm4teach/envs/history.py](llm4teach/envs/history.py).
- **Encoder:** three 3 × 3 convolutional layers with 16, 32 and 64 channels (padding 1, ReLU, no pooling), then flattened.
- **Heads:** separate actor and critic heads, each a 64-unit hidden layer with ReLU. The actor outputs 7 action logits (6 option choices for hierarchical RL), and the critic outputs one value.
- **Size:** 843,576 parameters on a 10 × 10 map, of which 23,728 are in the conv layers (the paper's "24K").
- **Training** ([scripts/train.py](scripts/train.py)): Adam with learning rate 1e-3 (paper Table 1) or 3e-4 (our rerun). Each iteration runs 3 epochs over minibatches of 128, with the gradient norm clipped at 0.5. The loss is the clipped PPO objective (ε = 0.2) plus a value loss (×0.5) and an entropy bonus (×0.001), from [llm4teach/rl/ppo.py](llm4teach/rl/ppo.py). LLM4Teach adds λ_i × KL(π_T ‖ π_θ) toward the teacher's action distribution, from [llm4teach/rl/distill.py](llm4teach/rl/distill.py).

## Setup (Windows, Python 3.12, NVIDIA GPU)

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Check the install:

```bash
.venv/Scripts/python.exe scripts/check_setup.py
```
