"""LLM teacher: prompts, LLM wrapper, answer parser, and pi_T (paper Eq. 1)."""

from .parse import extract_plan, plan_to_options
from .prompts import system_prompt
from .teacher import LLMTeacher, candidate_plans

__all__ = ["LLMTeacher", "candidate_plans", "extract_plan", "plan_to_options", "system_prompt"]
# HFChatLLM is imported from .llm directly, so tests and training don't need to load torch/transformers here.
