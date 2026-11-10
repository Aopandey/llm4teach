# LLM4Teach Re-implementation: Project Plan

**Course:** CS 5100, research-intensive pathway

**Paper:** Zhou, Hu, Zhao, Zhang, Liu, *Large Language Model as a Policy Teacher for Training Reinforcement Learning Agents*, IJCAI 2024 ([arXiv 2311.13373](https://arxiv.org/abs/2311.13373))

**Authors' code (reference only):** https://github.com/ZJLAB-AMMI/LLM4Teach

**Presentation + viva slot:** Dec 8–11, 2026. Target: all results, slides and rehearsal done by **Dec 6**.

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
| Scope | The 4 MiniGrid tasks, plus **Habitat Nav&Pick under WSL2** (professor's suggestion, Nov 9). An early feasibility check (Phase 0b) decides whether Habitat stays; MiniGrid comes first. |
| Novelty | The professor isn't sure a smaller-model size sweep alone is novel, unless it brings better results or an improvement. We'll propose one targeted improvement (§12) at office hours on Nov 10. |
| Teacher LLM | Local open instruct models on the RTX 3080 (10 GB) via Hugging Face `transformers`. They're free and expose logits. The largest model runs in 4-bit. |
| Generalization dataset | MiniGrid **KeyCorridor**, a standard library task the authors did not use. It has multiple rooms and the mission is "pick up the ball". |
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
| 0b | Nov 10–12 | Habitat feasibility check in WSL2: install habitat-sim and habitat-lab, render a rearrangement scene headless on the GPU, measure steps per second, and look for pre-trained Navigate/Pick skill checkpoints | Go/no-go on Habitat recorded in §9, with an estimated run time |
| 1 | Nov 10–13 | 4 DoorKey environments matching the authors' specs, historical observation, c(s) parser, 5 options with A*. A scripted "oracle" planner over the options checks that every task is solvable. | Oracle succeeds about 100% on all 4 tasks; parser output looks right |
| 2 | Nov 12–15 | LLM teacher: pick the 3 model sizes, CoT prompt, soft probabilities by sampling and by logits, prompt cache. Run **LLM solely** on 500 seeds per task. | First reproduction numbers vs Table 3's "LLM solely" rows |
| 3 | Nov 14–19 | Student model, buffer and GAE (Claude). **PPO update, distillation loss and λ schedule (you).** Then Baseline RL, LLM4Teach and Hierarchical RL. | Tests pass. LLM4Teach clearly learns SimpleDoorKey in a smoke run. |
| 4 | Nov 19–26 | Main runs in the background: 4 tasks × 3 methods × 3 seeds. Fig. 4 ablation. | Fig. 3, Table 3 and Fig. 4 reproductions drafted |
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

## 9. Deviations from the paper (fill in as we go)
- The teacher LLM is a set of small open models (about 1–8B) instead of ChatGLM-turbo (about 130B).
- Habitat runs under WSL2 instead of native Linux. Its scope (steps, skills) depends on the Phase 0b check.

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
- **Teacher as lookup table:** c(s) is templated, so in MiniGrid the LLM teacher reduces to a lookup table over a small set of descriptions.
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
