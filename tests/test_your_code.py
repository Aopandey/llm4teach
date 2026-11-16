"""Tests for the parts YOU implement: llm4teach/rl/ppo.py and llm4teach/rl/distill.py.

Run:  .venv/Scripts/python.exe -m pytest tests/test_your_code.py -v
Every expected number below is worked out by hand in the comments, so you can check your math.
"""

import math

import pytest
import torch

from llm4teach.rl.distill import distill_loss, lambda_schedule
from llm4teach.rl.ppo import ppo_loss

T = torch.tensor


def call_ppo(new_lp, old_lp, adv, values=None, old_values=None, returns=None, entropy=None, **kw):
    n = len(new_lp)
    zeros = torch.zeros(n)
    return ppo_loss(T(new_lp), T(old_lp), T(adv),
                    values if values is not None else zeros, old_values if old_values is not None else zeros,
                    returns if returns is not None else zeros, entropy if entropy is not None else zeros, **kw)


# ---------------------------------------------------------------- PPO
def test_ppo_unchanged_policy_is_minus_mean_advantage():
    # ratio = exp(0) = 1, nothing clipped, value/entropy terms 0  ->  loss = -mean(A) = -(1 + 3)/2
    loss = call_ppo([-1.0, -2.0], [-1.0, -2.0], [1.0, 3.0])
    assert torch.isclose(loss, T(-2.0))


def test_ppo_clips_large_ratio_with_positive_advantage():
    # ratio = e^{ln 2} = 2, A = +1:  min(2*1, clip(2)=1.2 * 1) = 1.2  ->  loss = -1.2
    loss = call_ppo([math.log(2.0)], [0.0], [1.0])
    assert torch.isclose(loss, T(-1.2))


def test_ppo_clips_small_ratio_with_negative_advantage():
    # ratio = 0.5, A = -1:  min(0.5*-1, clip(0.5)=0.8 * -1) = min(-0.5, -0.8) = -0.8  ->  loss = +0.8
    loss = call_ppo([math.log(0.5)], [0.0], [-1.0])
    assert torch.isclose(loss, T(0.8))


def test_ppo_does_not_clip_in_the_helpful_direction():
    # ratio = 2, A = -1:  min(-2, -1.2) = -2  (pessimistic bound keeps the unclipped term)  ->  loss = +2
    loss = call_ppo([math.log(2.0)], [0.0], [-1.0])
    assert torch.isclose(loss, T(2.0))


def test_ppo_clipped_value_loss():
    # old V = 0, new V = 1, R = 1:  unclipped (1-1)^2 = 0;  V_clip = 0 + clip(1, -.2, .2) = 0.2 -> (0.2-1)^2 = 0.64
    # value_loss = max(0, 0.64) = 0.64;  loss = policy(0) + 0.5 * 0.64 = 0.32
    loss = call_ppo([0.0], [0.0], [0.0], values=T([1.0]), old_values=T([0.0]), returns=T([1.0]))
    assert torch.isclose(loss, T(0.32))


def test_ppo_entropy_bonus_lowers_loss():
    # loss = 0 + 0 - 0.001 * mean([2, 4]) = -0.003
    loss = call_ppo([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], entropy=T([2.0, 4.0]))
    assert torch.isclose(loss, T(-0.003))


def test_ppo_gradients_reach_policy_and_critic():
    new_lp = T([-0.5, -1.0], requires_grad=True)
    values = T([0.3, -0.2], requires_grad=True)
    loss = ppo_loss(new_lp, T([-0.6, -0.9]), T([1.0, -1.0]), values, T([0.0, 0.0]), T([1.0, 0.0]), torch.zeros(2))
    loss.backward()
    assert new_lp.grad is not None and new_lp.grad.abs().sum() > 0
    assert values.grad is not None and values.grad.abs().sum() > 0


# ---------------------------------------------------------------- distillation
def test_distill_zero_when_student_equals_teacher():
    p = T([[0.7, 0.3, 0.0], [0.0, 0.0, 1.0]])
    assert torch.isclose(distill_loss(torch.log(p.clamp_min(1e-12)), p), T(0.0), atol=1e-6)


def test_distill_known_value():
    # teacher (1, 0), student (0.5, 0.5):  KL = 1*(log 1 - log 0.5) + 0 = ln 2 ;  0*log0 must be 0, not NaN
    loss = distill_loss(torch.log(T([[0.5, 0.5]])), T([[1.0, 0.0]]))
    assert torch.isclose(loss, T(math.log(2.0)))


def test_distill_averages_over_batch_and_uses_weights():
    student = torch.log(T([[0.5, 0.5], [0.5, 0.5]]))
    teacher = T([[1.0, 0.0], [0.5, 0.5]])  # KL row 1 = ln 2, row 2 = 0
    assert torch.isclose(distill_loss(student, teacher), T(math.log(2.0) / 2))
    assert torch.isclose(distill_loss(student, teacher, weights=T([0.0, 1.0])), T(0.0))
    assert torch.isclose(distill_loss(student, teacher, weights=T([1.0, 0.0])), T(math.log(2.0) / 2))


def test_distill_gradient_moves_student_toward_teacher():
    logits = torch.zeros(1, 3, requires_grad=True)
    teacher = T([[0.0, 1.0, 0.0]])
    before = distill_loss(torch.log_softmax(logits, -1), teacher)
    before.backward()
    with torch.no_grad():
        logits -= 1.0 * logits.grad
    after = distill_loss(torch.log_softmax(logits, -1), teacher)
    assert after < before and torch.argmax(logits).item() == 1


# ---------------------------------------------------------------- lambda schedule
@pytest.mark.parametrize("i, expected", [
    (0, 10.0),        # start at lam0
    (500, 5.05),      # 10 - (9.9/1000)*500
    (999, 0.1099),    # still decaying
    (1000, 0.1),      # hold lam_c ...
    (1999, 0.1),
    (2000, 0.0),      # ... teacher disconnected
    (5000, 0.0),
])
def test_lambda_schedule_paper_default(i, expected):
    assert lambda_schedule(i) == pytest.approx(expected, abs=1e-4)


def test_lambda_schedule_other_settings_from_appendix_a7():
    # "constant": lam0 = lam_c = 0.1 until i2
    assert lambda_schedule(0, lam0=0.1, lam_c=0.1, i1=2000, i2=2000) == pytest.approx(0.1)
    # "linear to zero": lam_c = 0
    assert lambda_schedule(500, lam0=10, lam_c=0.0, i1=1000, i2=1000) == pytest.approx(5.0)
    assert lambda_schedule(1000, lam0=10, lam_c=0.0, i1=1000, i2=1000) == 0.0
