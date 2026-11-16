"""PPO loss (Schulman et al. 2017), as used by the authors.   >>> YOU WRITE THIS FILE <<<

Check your work with:   .venv/Scripts/python.exe -m pytest tests/test_your_code.py -k ppo -v
"""

import torch


def ppo_loss(
    new_log_probs: torch.Tensor,   # (N,) log pi_theta(a_t|s_t) under the CURRENT network (has gradient)
    old_log_probs: torch.Tensor,   # (N,) log pi_old(a_t|s_t) recorded when the data was collected (no gradient)
    advantages: torch.Tensor,      # (N,) A_t, already normalised
    values: torch.Tensor,          # (N,) V_theta(s_t) under the CURRENT network (has gradient)
    old_values: torch.Tensor,      # (N,) V_old(s_t) recorded at collection time
    returns: torch.Tensor,         # (N,) discounted return R_t (the critic's target)
    entropy: torch.Tensor,         # (N,) entropy of pi_theta(.|s_t)
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.001,
) -> torch.Tensor:
    """Return the scalar PPO loss to MINIMISE:

        loss = policy_loss + vf_coef * value_loss - ent_coef * mean(entropy)

    1. Probability ratio:   r_t = pi_theta(a_t|s_t) / pi_old(a_t|s_t) = exp(new_log_probs - old_log_probs)

    2. Clipped surrogate (we maximise it, so the loss is its negative):
           policy_loss = - mean( min( r_t * A_t ,  clip(r_t, 1 - eps, 1 + eps) * A_t ) )

    3. Clipped value loss (the authors clip the critic too, with the same eps):
           V_clip     = old_values + clip(values - old_values, -eps, +eps)
           value_loss = mean( max( (values - R_t)^2 , (V_clip - R_t)^2 ) )
       (no 1/2 factor, matching the authors' code)

    4. Entropy bonus: subtracting ent_coef * mean(entropy) rewards keeping the policy random,
       which helps exploration.

    Useful torch functions: torch.exp, torch.clamp, torch.min, torch.max, .mean(), .pow(2)
    """
    raise NotImplementedError("TODO (you): implement the PPO loss")
