"""Output formatting — convert Persona objects to LLM-ready prompts."""

from .prompt_builder import build_prompt, build_prompts, build_system_prompt
from .behavior_adapter import adapt_behavior, adapt_and_format, BehaviorHints

__all__ = [
    "build_prompt",
    "build_prompts",
    "build_system_prompt",
    "adapt_behavior",
    "adapt_and_format",
    "BehaviorHints",
]
