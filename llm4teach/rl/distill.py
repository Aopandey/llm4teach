"""Teacher distillation term and its annealing schedule (paper Eq. 2 and 3).   >>> YOU WRITE THIS FILE <<<

The student's full loss each update is
    L(theta) = L_PPO(theta) + lambda_i * distill_loss(...)
so distill_loss pulls the student's action distribution toward the LLM teacher's, and
lambda_schedule decides how hard to pull at training iteration i.

Check your work with:   .venv/Scripts/python.exe -m pytest tests/test_your_code.py -k "distill or schedule" -v
"""

import torch


def distill_loss(
    student_log_probs: torch.Tensor,     # (N, A) log pi_theta(a|s) for all A actions (has gradient)
    teacher_probs: torch.Tensor,         # (N, A) pi_T(a|s), each row sums to 1, may contain zeros
    weights: torch.Tensor | None = None, # (N,) optional per-state weights (our confidence-weighting, Phase 5)
) -> torch.Tensor:
    """Mean KL divergence from teacher to student:

        KL(pi_T || pi_theta) = sum_a pi_T(a|s) * ( log pi_T(a|s) - log pi_theta(a|s) )

    computed per state (row), then averaged over the batch. With `weights`, use
        mean_s( w_s * KL_s )
    instead (weights=None means every w_s = 1).

    Careful: teacher_probs contains exact zeros, and 0 * log 0 must count as 0 (not NaN).
    torch.xlogy(x, y) computes x * log(y) and returns 0 where x == 0, which handles this.

    Why KL and not just "cross-entropy"? They differ by sum_a pi_T log pi_T, which does not
    depend on theta, so the gradients are identical; KL is 0 exactly when student == teacher.
    """
    # Mask actions outside the teacher's support before multiplying, even if
    # their student log probabilities are negative infinity.
    supported_student_log_probs = student_log_probs.masked_fill(teacher_probs == 0, 0.0)
    teacher_term = torch.xlogy(teacher_probs, teacher_probs)
    student_term = teacher_probs * supported_student_log_probs
    kl_per_state = (teacher_term - student_term).sum(dim=-1)
    if weights is not None:
        kl_per_state = weights * kl_per_state
    return kl_per_state.mean()


def lambda_schedule(i: int, lam0: float = 10.0, lam_c: float = 0.1, i1: int = 1000, i2: int = 2000) -> float:
    """Annealing coefficient lambda_i (paper Eq. 3; the values are the schedule that worked, App. A.7):

        lambda_i = lam0 - k * i     if i < i1        with k = (lam0 - lam_c) / i1   (linear decay)
                   lam_c            if i1 <= i < i2  (hold a small constant)
                   0                if i >= i2       (teacher disconnected: plain RL from here on)
    """
    if i >= i2:
        return 0.0
    if i >= i1:
        return lam_c
    return lam0 - ((lam0 - lam_c) / i1) * i
