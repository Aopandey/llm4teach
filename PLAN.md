# LLM4Teach Re-implementation: Project Plan

**Course:** CS 5100, research-intensive pathway

**Paper:** Zhou, Hu, Zhao, Zhang, Liu, *Large Language Model as a Policy Teacher for Training Reinforcement Learning Agents*, IJCAI 2024 ([arXiv 2311.13373](https://arxiv.org/abs/2311.13373))

**Authors' code (reference only):** https://github.com/ZJLAB-AMMI/LLM4Teach

**Presentation + viva slot:** **Wednesday, Dec 9, 2026, 1:15 pm** (booked). Target: all results, slides and rehearsal done by **Dec 6**.

This is a living document. Update the phase checkboxes, the deviations log (§9) and the critique log (§11) as we go.

---

## 1. What the professor requires

**Deliverables**

| Deliverable | Details |
|---|---|
| Re-implementation | Core methods from scratch in Python 3. Reproduce the paper's results on the original environments, then test generalization on a different but similar dataset. |
| Source code + results-summary slides | Due by Dec 11 |
| Presentation | 15 minutes or less, plus Q&A. Timing: intro 2, related work 2, problem statement 3, methods 3, results 3, conclusions 2 |
| Viva voce | 30 minutes on course material and novel problems. Expect math. Graded 0–5 |

**Presentation rubric (10 points)**

| Item | Points |
|---|---|
| Problem contextualization | 1 |
| Accuracy and understanding | 2 |
| Organization | 2 |
| Delivery and visuals | 1 |
| **Re-implementation results** | **3** |
| Q&A | 1 |

**Hard rules**
- A talk that only summarizes the paper **fails**. It needs a critical evaluation, 3–5 related papers and a clear takeaway.
- Don't present low-level code in the talk. Focus on how well the replication worked and what we learned.

## 2. Decisions

| Topic | Decision |
|---|---|
| Scope | The 4 MiniGrid tasks, plus **Habitat Nav&Pick on the NEU cluster**. On Nov 29 the professor said **not to drop Habitat**, and cluster access is granted. Habitat runs at reduced scale in two tiers (§13), and MiniGrid stays the priority. |
| Novelty | Office hours, Nov 10: weighted distillation is common. The current plan counts as a meaningful contribution, but at **workshop level, not conference level**. Literature check in §12. |
| Teacher LLM | Local open instruct models on the RTX 3080 (10 GB) via Hugging Face `transformers`. They're free and expose logits. The largest model runs in 4-bit. |
| Generalization dataset | MiniGrid **KeyCorridor** (**approved by the professor, Nov 10**). It's a standard library task the authors did not use, with multiple rooms and the mission "pick up the ball". |
| Teacher LLM family | Qwen3 at 1.7B, 4B and 8B (one family, so size is the only variable). Confirm against the model cards before downloading. |
| Communication | The professor invites questions on Campuswire at any time. |
| Coding split | **Hybrid.** Claude builds environments, parser, options, LLM teacher, baselines, experiment and plotting scripts. **You write the PPO update, the distillation loss and the λ schedule**, against tests Claude provides. |
| Repo | `llm4teach/` (this folder), git, private GitHub repo |

## 3. What we reproduce and what we add

**Reproduce (original environments)**
- **Table 3 + Fig. 3.** 4 tasks (SimpleDoorKey, ColoredDoorKey, LavaDoorKey, DivergedDoorKey) × {LLM4Teach, Hierarchical RL, Baseline RL, LLM solely}. Each gets a learning curve of return and success rate versus iteration, plus a final-performance table.
- **Fig. 4.** Uncertainty-aware vs hard instructions on DivergedDoorKey: soft by sampling, soft by logits, and hard.
- **Fig. 7 (stretch).** Sensitivity to the λ annealing schedule on ColoredDoorKey.

**Add (our contribution and critique evidence)**
- **Generalization:** KeyCorridor with the same 5 options.
- **Teacher-size sweep:** about 1B, about 3–4B and about 7–8B teachers. This turns "use a smaller model" into a research question: does the student still beat a weak teacher?
- **No-LLM control:** a teacher that picks options uniformly at random. This separates what the LLM contributes from what the hand-coded options contribute.
- **Statistics:** 3 training seeds per configuration, reported as mean ± 95% CI. The paper reports no seed variance.

## 4. Method (what the code implements)

**MDP:** ⟨S, A, T, R, γ⟩.

**Student policy:** π_θ(a|s) is a small actor-critic. The paper reports a size of about 24K.

**Teacher (Eq. 1)**

    π_T(a|s) = Σ_k Pr_LLM(k | c(s)) · π_k(a|s)

- c(s) is a templated text description of the state, e.g. "Agent sees a red key, a blue door; holds nothing".
- k ranges over the 5 parameterized options {explore, go to <obj>, pickup <obj>, drop, open <obj>}.
- Each option π_k is a Dirac delta over primitive actions.
- Pr_LLM is estimated two ways:
  1. **Sampling:** query the LLM N times with chain-of-thought (CoT) prompting, then histogram the parsed decisions (self-consistency).
  2. **Logits:** score each candidate option string by its token log-likelihood and softmax over the candidates (SayCan-style).

**Student loss (Eq. 2)**

    L(θ) = L_PPO(θ) + λ_i · E_{s∼π_θ} KL(π_T(·|s) ‖ π_θ(·|s))

**Annealing (Eq. 3)**

    λ_i = λ0 − k·i    for i < i1
          λc          for i1 ≤ i < i2
          0           otherwise          (the teacher is disconnected at i2)

**Paper's working schedule (App. A.7):** λ0 = 10, λc = 0.1, i1 = 1000, i2 = 2000, k = (λ0 − λc) / i1.

**Baselines**
- **LLM solely:** the LLM picks the option and the option acts. No learning.
- **Hierarchical RL:** PPO whose actions are the options.
- **Baseline RL:** flat PPO from scratch, with the same network and loss as the student and λ = 0.

## 5. Code layout and ownership

```
llm4teach/
  PLAN.md
  requirements.txt
  llm4teach/
    envs/       historical-observation base env, 4 DoorKey tasks, KeyCorridor adapter        [Claude]
    text/       c(s) parser: state -> templated description                                   [Claude]
    options/    A*, explore, go_to, pickup, drop, open                                        [Claude]
    teacher/    prompts (CoT + example), LLM wrapper (sampling + logits), cache, π_T          [Claude]
    rl/
      model.py    student actor-critic (~24K params)                                          [Claude]
      buffer.py   rollout storage + GAE                                                       [Claude]
      ppo.py      clipped surrogate, value loss, entropy, minibatch epochs, grad clipping     [YOU]
      distill.py  KL(π_T ‖ π_θ) term and λ_i schedule                                         [YOU]
    baselines/  llm_solely, hierarchical (PPO over options)                                   [Claude]
  scripts/      build_teacher_cache, train, evaluate, plot                                    [Claude]
  tests/        unit tests, including tests for ppo.py and distill.py                         [Claude]
  results/      run logs, eval CSVs, figures
```

For the [YOU] files, Claude writes the function signatures, docstrings with the math, and tests. You fill in the bodies. Claude reviews.

## 6. Phases

| # | Dates | Work | Done when |
|---|---|---|---|
| 0 | Nov 9–10 | Setup: venv, PyTorch (CUDA), gymnasium, minigrid, transformers; git + private GitHub repo | GPU visible from PyTorch; a MiniGrid env renders; first commit pushed |
| 0b | Nov 10–14 | Habitat feasibility check on the NEU cluster (once the professor arranges access): install habitat-sim and habitat-lab, run a rearrangement scene headless on a cluster GPU, measure steps per second, and look for pre-trained Navigate/Pick skill checkpoints | Go/no-go on Habitat recorded in §9, with an estimated run time |
| 1 ✅ Nov 9 | Nov 10–13 | 4 DoorKey environments matching the authors' specs, historical observation, c(s) parser, 5 options with A*. A scripted "oracle" planner over the options checks that every task is solvable. | Oracle succeeds about 100% on all 4 tasks; parser output looks right |
| 2 ✅ Nov 12 | Nov 12–15 | LLM teacher: pick the 3 model sizes, CoT prompt, soft probabilities by sampling and by logits, prompt cache. Run **LLM solely** on 500 seeds per task. | First reproduction numbers vs Table 3's "LLM solely" rows |
| 3 ✅ Nov 29 | Nov 14–19 | Student model, buffer and GAE (Claude). **PPO update, distillation loss and λ schedule (you).** Then Baseline RL, LLM4Teach and Hierarchical RL. | Tests pass. LLM4Teach clearly learns SimpleDoorKey in a smoke run. |
| 4 🔄 Nov 29 | Nov 19–26 | Main runs in the background: 4 tasks × 3 methods × 3 seeds. Fig. 4 ablation. | Fig. 3, Table 3 and Fig. 4 reproductions drafted |
| 5 | Nov 24–Dec 1 | KeyCorridor (multi-room explore option, mission-aware prompt). Teacher-size sweep. No-LLM control. | Extension results and plots |
| 6 | Dec 1–6 | Final figures, results-summary slides, 15-minute talk, critique, rehearsal, Q&A prep. Viva prep in parallel. | Deck rehearsed under 15 minutes |

## 7. Experiment matrix (initial; compute checked after Phase 3)

| Experiment | Tasks | Methods / variants | Seeds | ~Runs |
|---|---|---|---|---|
| Main (Fig. 3 / Table 3) | 4 DoorKey | LLM4Teach, HRL, Baseline RL (+ LLM solely eval) | 3 | 36 |
| Uncertainty ablation (Fig. 4) | DivergedDoorKey | soft-sampling, soft-logits, hard | 3 | 6 new |
| Generalization | KeyCorridor | LLM4Teach, HRL, Baseline RL (+ LLM solely) | 3 | 9 |
| Teacher-size sweep | ColoredDoorKey, LavaDoorKey | 3 teacher sizes | 3 | 12 new |
| No-LLM control | 4 DoorKey | uniform-over-options teacher | 3 | 12 |
| Improvement (§12) | 2 DoorKey tasks × 3 teacher sizes | paper's method vs our improvement | 3 | ~18 new |
| Habitat (if go) | Nav&Pick | LLM4Teach, HRL, Baseline RL (+ LLM solely) | 1–3 | 3–9 |
| λ schedule (stretch) | ColoredDoorKey | 4 schedules | 1–3 | 4–12 |

**Evaluation protocol (paper):**
- During training, evaluate every 10 iterations on 10 test seeds.
- Final numbers come from 1000 test episodes.
- LLM solely is evaluated over 500 seeds.
- Run length: SimpleDoorKey up to 10k iterations, the other tasks up to 20k. Baseline RL may be capped if compute requires it; that goes in §9.

## 8. Hyperparameters (paper Table 1, MiniGrid PPO)

| Parameter | Value |
|---|---|
| Trajectories per iteration | 10 |
| Epochs per iteration | 3 |
| Minibatch size | 128 |
| Entropy coefficient | 0.001 |
| Value-loss coefficient | 0.5 |
| γ | 0.99 |
| Learning rate | 1e-3 |
| Clip ε | 0.2 |
| Max grad norm | 0.5 |
| GAE λ | Not reported for MiniGrid. Use 0.95 (the Habitat value). |

## 8b. Findings from the authors' released code (read Nov 9)

The code differs from the paper in ways that matter. We follow the **code** for environment specs (it produced their numbers) and note every difference.

**Environments (env/)**
- **Grid and rooms:** the grid is `maxRoomSize` × `maxRoomSize` (10×10). The room size is drawn uniformly from 5–10 on each axis, anchored at the top-left. Episodes are capped at `max_steps = 150`. **The agent's view is only 3×3**; MiniGrid's default is 7.
- **SimpleDoorKey:** 1 locked door of a random color on a random wall, plus 1 key of the same color.
- **ColoredDoorKey:** the door is always blue. There are exactly 2 keys, one blue and one red. Neither key is placed in the cell in front of the door.
- **LavaDoorKey:** SimpleDoorKey plus **1 lava tile**, not placed in front of the door.
- **DivergedDoorKey** (`twodoor.py`): a **20×20 room** with 2 same-colored locked doors on opposite walls. The key is in the central 2×2 cells. Opening either door counts as success.
- **Success and reward:** the episode succeeds when a `toggle` opens the door. The reward is `1 − 0.9·t/T`.
- **Observation:** the whole grid as remembered, shape (W, H, 4). The first 3 channels are MiniGrid's encoding with never-seen cells set to 0. The 4th channel holds the agent's direction at its own cell and 4 everywhere else.

**Teacher, prompts and options**
- **No live LLM by default.** `planner.py` ships hard-coded LLM answers (`offline=True`):
  - SimpleDoorKey: 6 entries, each mapping a scene description to plans with probabilities.
  - ColoredDoorKey: 14 entries, with colors canonicalized to color1/color2.
  - TwoDoor: 9 entries.

  The live-LLM path points at **vicuna-33b**, not ChatGLM-turbo. **The MiniGrid "LLM teacher" is a lookup table over at most about 14 descriptions.**
- **Lava is never described.** LavaDoorKey reuses the SimpleDoorKey planner, whose descriptions don't mention lava, so the LLM is never told lava exists. The go-to planner also treats lava as walkable. The paper blames failures like "moving into the lava" on the LLM, but they are produced by the description and the skills.
- **Go-to uses uniform-cost search** (Dijkstra) over (x, y, direction) states, not A* with a heuristic.
- **Pickup, drop and open are single primitive actions.** They aren't the multi-step options described in App. A.4, which say pickup auto-drops a held object and drop finds the nearest free cell.
- **Explore is a greedy rule.** It goes forward if unseen cells lie ahead, otherwise turns toward unseen cells, and ends when none are left. It is not a row-by-row scan.
- **Composition:** a plan is a list of skills, re-evaluated at every step. The first skill that gives an action wins. If nothing does, the fallback is action 6 (done, which is a no-op).
- **Sampling:** 10 LLM queries per new description, with the answer parsed from `Action: {...}`. The CoT prompt is in `prompt/task_info.json`.

**Training (algos/, Game.py)**
- **λ schedule differs from the paper:** it starts at 10 and drops by 0.005 per iteration down to 0.1, which takes about 1980 iterations. It stays at 0.1 until **iteration 3000** and then goes to 0. The paper says i1 = 1000 and i2 = 2000.
- **Distillation loss:** `−Σ π_T · log π_θ`, which is the cross-entropy, equal to the KL divergence up to a constant.
- **PPO details:** value clipping is used and GAE λ is 0.95. Each iteration collects at least 10 trajectories and at least 256 samples.
- **Student size:** three 3×3 conv layers (16→32→64) **with padding**, then 64-unit actor and critic heads. On a 10×10 input that is about 850K parameters. **The paper's "24K" counts only the conv layers.**
- **Evaluation during training:** 10 episodes on random seeds, with stochastic (sampled) actions.

## 9. Deviations from the paper (fill in as we go)
- The teacher LLM is a set of small open models (about 1–8B) instead of ChatGLM-turbo (about 130B).
- **DivergedDoorKey size:** a 10×10 room with a 60-step limit, not the repo's 20×20 room with 150 steps.
  - Every method's (return, length, success) triple in Table 3 implies a step limit of T ≈ 60 for this task. The other three tasks imply T ≈ 150, which matches the repo.
  - A 10×10 room reproduces their best numbers: our oracle gets 100% success, return 0.64 and 24 steps, against the paper's HRL at 98%, 0.59 and 27 steps.
  - The repo configuration is still available (`min_room=20, max_room=20, max_steps=150`). There, the oracle reaches only 71% success with 116-step episodes.
- **Explore option:** frontier search (walk to the nearest pose facing a reachable unseen cell), not the authors' greedy forward/turn rule.
  - A from-scratch version of their rule spiralled along the walls and did worse (88–95% oracle success on the 10×10 tasks).
  - Frontier explore matches the paper's SimpleDoorKey "LLM solely" row closely: 20.2 steps and return 0.88, against their 22.3 steps and 0.87.
- **Go-to** uses A* with a Manhattan heuristic instead of uniform-cost search. Both give the same shortest paths.
- **Visibility:** computed with MiniGrid's standard occlusion rule instead of the authors' custom propagation.

**Phase 1 oracle results** (`results/phase1_oracle.csv`, 1000 episodes per task, perfect planner over the 5 options)

| Task | Success | Return | Length |
|---|---|---|---|
| SimpleDoorKey | 100% | 0.88 | 20.2 |
| ColoredDoorKey | 99.8% | 0.85 | 25.6 |
| LavaDoorKey (lava-aware skills) | 100% | 0.88 | 20.4 |
| DivergedDoorKey (10×10, 60 steps) | 100% | 0.64 | 24.2 |
| LavaDoorKey with the **authors' lava-walkable skills** | **75.2%** | 0.67 | 17.2 |
- Habitat runs headless on the Explorer cluster (conda env), at reduced scale (section 13).
- **Habitat pick runs to completion once it starts (Dec 3).** Pick is one scripted multi-step option: a magic grasp, then the task's arm controller brings the end effector back to rest (`pick_success` unchanged). After it grasps, it keeps control until it finishes, and only then is a new plan requested (call-and-return), in both scripted and teacher modes. MiniGrid, and Habitat's navigate, re-plan every step.
  - **Why:** once it holds the object, Qwen3-8B answers "no action" in all 10 samples. Re-planning every step would stop the pick halfway, with the arm short of rest.
- **Habitat simulator faults: one frozen list, two scores (Dec 3, decided before any eval result).**
  - **Rule:** an evaluation episode is a confirmed early simulator fault if, reset exactly as in the evaluation with the robot standing still, `force_terminate` fires within **5 steps** and the triggering contact does not involve the robot. A late stand-still failure alone never qualifies.
  - **Example:** 35555 (plant against a chest-of-drawers drawer, 2.45e9 N at step 2) is confirmed from its original spawn.
  - **Frozen list:** `scripts/slurm/navpick_sim_faults.json`, decided from the stand-still screen and committed. Check, scripted and teacher all read it and refuse to run without it.
  - **Scores:** the headline is success over all 50 episodes; the second score excludes the listed faults. Both are reported for scripted and teacher alike.
  - **Smoke test:** a listed episode is replaced by the next valid one in the same scene.
  - **Unchanged:** the force limit and `pick_success`.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Small LLM is too weak (low LLM-solely score) | That is itself a finding. The no-LLM control shows whether the student still benefits. Try the 7–8B model in 4-bit. |
| Baseline RL runs to 20k iterations are slow on CPU | Run seeds in parallel across the 8 cores. Cap iterations and document it. Baseline RL barely learns in the paper anyway. |
| LLM queries are slow | Cache keyed by the description text. The prompt set is small because c(s) is templated. Precompute offline in batches. |
| 4-bit quantization problems on Windows | Fall back to a smaller model in fp16, or GGUF via llama.cpp, which also returns logprobs. |
| Single-room options don't transfer to KeyCorridor | Extend explore to open unlocked doors. Report it honestly; it is part of the generalization finding. |
| Habitat under WSL2: headless GPU rendering may fail, and 10M-step runs are long on one 3080 | Feasibility check first (Phase 0b). Use pre-trained skills if available, reduce steps, or drop it and document why. |
| λ schedule fragile (paper Fig. 7) | Use the paper's working schedule first. Treat sensitivity as a stretch experiment. |

## 11. Critique log (material for the talk)
- **Final performance:** Hierarchical RL with the same options matches or beats LLM4Teach on final success rate in ColoredDoorKey (95.8% vs 94.0%) and DivergedDoorKey (98.0% vs 93.1%). The gain is sample efficiency, not final performance.
- **Fragile schedule:** only 1 of the 4 λ schedules in Fig. 7 worked.
- **Weak baseline:** the flat-PPO baseline uses no exploration bonus under sparse reward.
- **No variance:** the paper reports no training-seed variance.
- **Hand-engineered options:** the options (A* navigation, systematic exploration) carry a lot of the competence. How much comes from the LLM is an open question, and our no-LLM control tests it.
- **Teacher as lookup table:** c(s) is templated, so in MiniGrid the LLM teacher reduces to a lookup table over a small set of descriptions. The released code literally ships that table (`planner.py`, `offline=True`), with 6–14 entries per task.
- **Lava failures aren't the LLM's fault.** The LLM is never told about lava, and the go-to and explore skills walk through it. Even a perfect planner using those skills succeeds only 75% of the time on LavaDoorKey (our Phase 1 oracle). So most of the paper's "LLM solely" failures there (54.6% success) come from the description and the skills, yet the paper attributes "moving into the lava" to the LLM.
- **A sharp jump with teacher size (Phase 2, "LLM solely").** Qwen3-1.7B and 4B solve 0% of SimpleDoorKey, while 8B solves 100%. The small models make "inconsistent" plans: going to an unseen key, or opening a door without walking to it. Because the options run only primitive actions, one such plan stalls the agent forever. The paper's interface is brittle to weak teachers. That gives our teacher-scale study its first result.
- **Code and paper disagree.** The released code differs from the paper on several points:
  - The λ schedule: the teacher is switched off at iteration 3000 in the code, 2000 in the paper.
  - The student size: about 850K parameters, not 24K.
  - The options: primitive pickup, drop and open, not the multi-step options of App. A.4.
  - The DivergedDoorKey configuration: Table 3 implies a 60-step limit, but the repo's setup uses 150 steps.
  - The LLM: the code calls vicuna-33b, while the paper says ChatGLM-turbo.
- **Related papers for context:**
  - Kickstarting (Schmitt et al. 2018)
  - Hierarchical Kickstarting (Matthews et al. 2022)
  - SayCan (Ahn et al. 2022)
  - GLAM (Carta et al. 2023)
  - ELLM (Du et al. 2023)

## 12. Proposed improvement (to discuss Nov 10)

**Problem:** the paper's method assumes a strong teacher. A small LLM gives more wrong and less confident advice, and the student imitates all of it equally. The paper also shows the fixed λ schedule is fragile (Fig. 7).

**Candidate A: confidence-weighted distillation (recommended)**

    L(θ) = L_PPO(θ) + λ_i · E_s[ w(s) · KL(π_T(·|s) ‖ π_θ(·|s)) ],    w(s) = 1 − H(Pr_LLM(·|c(s))) / log K

- H is the entropy of the LLM's option distribution and K is the number of candidate options.
- The student copies the teacher where the LLM is confident and relies on RL where it isn't.
- We already estimate Pr_LLM, so this costs nothing extra.

**Candidate B: performance-adaptive λ**
- Instead of a hand-set schedule, decay λ according to how the student is doing compared with the teacher: fast once the student's evaluation return passes the teacher's "LLM solely" return, slow otherwise.
- This targets the schedule fragility in Fig. 7. The authors themselves suggest picking i1 when the KL term converges, so this automates their heuristic.

**How it's tested:** the teacher-size sweep becomes the testbed. The hypothesis is that the improvement helps more as the teacher gets weaker. That reframes the sweep from "same thing, smaller model" into "making small LLM teachers usable".

### 12a. Literature check (Nov 10): what already exists

Abstracts checked. Read the full papers before citing details.

| Prior work | What it does | Overlap with us |
|---|---|---|
| Shoaeinaeini & Harrison, *Guiding RL Using Uncertainty-Aware LLMs* ([arXiv 2411.14457](https://arxiv.org/abs/2411.14457), 2024 preprint) | Scales a fine-tuned LLM's influence on RL by its uncertainty (MC dropout, average entropy) through policy shaping. Run on **MiniGrid**. | **Candidate A's core idea.** Uncertainty-scaled LLM guidance on MiniGrid. |
| Bhatta et al., *ULPS: Uncertainty-Aware LLM-Guided Policy Shaping* ([arXiv 2606.06673](https://arxiv.org/abs/2606.06673), IEEE CAI 2026) | Entropy-based blending of a calibrated (fine-tuned BERT) LLM prior with PPO, on MiniGrid UnlockPickup | Same idea again, applied to PPO |
| Shenfeld et al., *TGRL* ([ICML 2023](https://proceedings.mlr.press/v202/shenfeld23a.html)) | Automatically balances imitating a suboptimal teacher against RL reward | **Candidate B (adaptive λ).** Already solved, in a general form. |
| *When to ASK* ([arXiv 2604.02226](https://arxiv.org/html/2604.02226), 2026) | Queries a language model only when the agent is uncertain | Gating LLM help by uncertainty, on the student's side |
| Da Silva et al., *RCMP* ([AAAI 2020](https://ojs.aaai.org/index.php/AAAI/article/view/6036)) | Asks for advice when the student's epistemic uncertainty is high | Classic uncertainty-aware advising |

**Verdict.** The professor was right. "Weight LLM guidance by its confidence" is not novel, and adaptive teacher weighting (TGRL) isn't either.

**What we have not found anywhere yet:**
1. **Teacher scale:** how LLM4Teach-style distillation behaves as the teacher shrinks, with zero-shot instruct models of 1.7B, 4B and 8B (no fine-tuning), against a **no-LLM control** (random options). This answers "how good does the teacher need to be, and when does a bad teacher hurt?"
2. **Self-consistency confidence inside the distillation loss:** prior work uses MC dropout on fine-tuned small models for policy shaping. We would use repeated-sampling agreement from a generative LLM, which works with any LLM, including API-only ones.
3. **Failure attribution:** separating LLM errors from interface errors (the description and the skills). Phase 1 already shows that lava failures come mostly from the skills, not the LLM.

**Reframed contribution (workshop-level, as the professor said):** an empirical study of *when a small LLM teacher helps*. The axes are teacher scale, a no-LLM control, and confidence weighting as one arm, compared against the closest prior methods in related work. The claim stays honest and the experiments stay the same.

## 13. Habitat at reduced scale, and the compressed timeline (Nov 29)

**Constraint:** there are no official pre-trained Navigate/Pick skill checkpoints (checked Nov 29). habitat-lab only ships training configs, and training the skills from scratch takes tens of millions of steps. The paper's full setup (10M DD-PPO steps plus self-trained ResNet skills) cannot fit in 10 days.

**Plan: same method, smaller scale, every deviation stated in the talk.**
- **Options:** scripted skills, the same idea as the MiniGrid A* skills. Habitat's oracle navigation (path planner) plus a "magic grasp" pick, instead of learned ResNet skills.
- **Translator:** the teacher's text description lists the objects and the target from the simulator's ground truth. This is a stand-in for the paper's vision-to-text translator.
- **Teacher:** Qwen3-8B with the same prompt structure as MiniGrid.
- **Training:** about 1–2M steps with one seed, instead of 10M.

**Tier 1 (must have, by Dec 3)**
- Habitat installed on the cluster (conda, headless).
- Nav&Pick running on a GPU node.
- The scripted skills working.
- The **LLM-solely** result in Habitat.
- **Status (Dec 3): done.** Eval job 12373170: scripted options and Qwen3-8B acting alone both reach 27/50 (54.0%), or 27/49 (55.1%) excluding the frozen fault 35555. The two modes match per episode on every recorded field and end reason (job 12373581): 27 successes, 12 force-limit terminations, 11 timed out empty-handed. See PROGRESS.md, Phase 6.

**Tier 2 (if Tier 1 is done by Dec 3)**
- Short **Baseline RL vs LLM4Teach** training in Habitat.

**If Tier 1 slips:** report the setup and whatever partial result exists, and explain why. Confirm this two-tier scope with the professor.

**Compressed timeline**

| Date | Who | Work |
|---|---|---|
| Nov 29–30 | You | Write the 3 functions. Log in to the cluster. |
| Nov 29–30 | Claude | Slurm job scripts, KeyCorridor, random-teacher control, Habitat install script |
| Dec 1 | Both | Launch the MiniGrid main grid (CPU jobs). Install Habitat and run a smoke test on a GPU node. |
| Dec 2–3 | Both | MiniGrid extensions (teacher sizes, random teacher, confidence weighting, KeyCorridor, soft vs hard). Habitat wrapper, scripted skills and LLM-solely. |
| **Dec 3** | Both | **Habitat go/no-go for Tier 2** |
| Dec 4–5 | Both | Habitat short training if go. All figures and tables. |
| Dec 5–7 | You | Slides, with a mock Q&A from Claude |
| Dec 8 | You | Rehearse under 15 minutes |
| **Dec 9, 1:15 pm** | You | Presentation and viva |

**If we fall behind, cut in this order:**
1. The λ-schedule ablation
2. The logits-variant runs
3. The 4B teacher in the extensions
4. Extra seeds for KeyCorridor
5. Habitat Tier 2

## 14. Collapse after teacher removal: diagnosed (Dec 2)

**What happened:** with the paper's hyperparameters (lr 1e-3, teacher removed at iteration 2000), the LLM4Teach student reaches 60–96% success while guided, then collapses to about 0% within roughly 500 iterations on Colored, Lava and Diverged.

**Diagnostic:** 18 runs on Diverged and Lava, 3 seeds each, success rate at iterations 3.5–4k (`results/summary/collapse_diagnostic.png`):

| Variant | Lava | Diverged |
|---|---|---|
| Default | 1% | 26% |
| Teacher never removed | 69% | 72% |
| Authors' code schedule (off at 3000) | 11% (collapses later) | 44% |
| **lr 3e-4** | **75%** | **94%** |

**Conclusions**
- Removing the teacher triggers the collapse, and delaying the removal only postpones it.
- The cause is the learning rate. Without the KL anchor, PPO updates at lr 1e-3 destroy the policy. Once success reaches 0, reward is 0 everywhere and nothing is left to learn from.
- With lr 3e-4 the student keeps improving **and surpasses its teacher** (Diverged: 94% vs the teacher's 66% acting alone). That's the paper's central claim, reproduced with one hyperparameter changed.
- This matches the paper's own App. A.7 remarks about post-removal "oscillation" and only 1 of 4 schedules working. **Critique point:** the result is fragile to hyperparameters the paper doesn't discuss.

**Next:** re-run the main grid with lr 3e-4 for all methods, so the comparison stays fair: `scripts/slurm/rerun_lr3e-4.txt`, 36 runs of 10k iterations.
- **Status (Dec 4):** job 12371683 finished 34/36. Tasks 3 and 4 (SimpleDoorKey HRL, seeds 0 and 1) were killed together on node c3028 (SIGKILL after 3:13:56, about 1.5 GB of 6 GB used; cause unconfirmed). Both are being rerun with the original settings, excluding c3028.
- **Done (Dec 4):** retry 12400443 completed both; 36/36 runs at iteration 9999. With lr 3e-4, LLM4Teach (Qwen3-8B) ends at 96 / 96 / 91 / 95% on Simple / Colored / Lava / Diverged (paper 96.4 / 94.0 / 90.9 / 93.1%) with no post-removal collapse. The talk's Figure 3 is `results/summary/fig3_lr3e-4.png`; the side-by-side table is `results/summary/table3_lr.md`.
