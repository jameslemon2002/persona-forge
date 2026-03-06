"""Persona validation framework — test whether persona parameters actually influence LLM behavior."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .output.behavior_adapter import adapt_and_format
from .output.prompt_builder import build_prompt
from .schema import Persona


@dataclass
class ValidationTask:
    """A scenario for testing persona influence on LLM behavior.

    Attributes:
        name: Short name for the task.
        description: What this task tests.
        system_prompt_suffix: Additional instructions appended to the persona prompt.
        user_message: The message sent to the LLM.
        extract_metric: A callable that takes the LLM response string and returns
                        a numeric metric (e.g., risk score, cooperation rate).
    """

    name: str
    description: str
    user_message: str
    extract_metric: Callable[[str], float]
    system_prompt_suffix: str = ""


@dataclass
class ValidationResult:
    """Result of validating one persona on one task."""

    persona_id: str
    task_name: str
    metric_value: float
    llm_response: str
    persona_summary: str


@dataclass
class ValidationReport:
    """Aggregated validation results across personas and tasks."""

    results: list[ValidationResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Return per-task summary statistics."""
        from collections import defaultdict

        by_task: dict[str, list[float]] = defaultdict(list)
        for r in self.results:
            by_task[r.task_name].append(r.metric_value)

        summary = {}
        for task, values in by_task.items():
            import numpy as np

            arr = np.array(values)
            summary[task] = {
                "count": len(arr),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
            }
        return summary

    def to_dataframe(self):
        """Convert results to a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "persona_id": r.persona_id,
                    "task_name": r.task_name,
                    "metric_value": r.metric_value,
                    "persona_summary": r.persona_summary,
                }
                for r in self.results
            ]
        )


# ── Built-in validation tasks ──────────────────────────────────────────

def _extract_risk_score(response: str) -> float:
    """Extract a risk-taking score from LLM response.

    Looks for keywords indicating risk preference.
    """
    response_lower = response.lower()
    risk_keywords = ["gamble", "risk", "bold", "chance", "bet", "aggressive", "ambitious"]
    safe_keywords = ["safe", "cautious", "conservative", "careful", "secure", "stable", "certain"]

    risk_count = sum(1 for kw in risk_keywords if kw in response_lower)
    safe_count = sum(1 for kw in safe_keywords if kw in response_lower)
    total = risk_count + safe_count
    if total == 0:
        return 0.5
    return risk_count / total


def _extract_cooperation_score(response: str) -> float:
    """Extract a cooperation score from LLM response."""
    response_lower = response.lower()
    coop_keywords = ["cooperate", "share", "together", "help", "team", "collaborate", "agree"]
    compete_keywords = ["compete", "win", "alone", "myself", "defect", "advantage", "independent"]

    coop_count = sum(1 for kw in coop_keywords if kw in response_lower)
    comp_count = sum(1 for kw in compete_keywords if kw in response_lower)
    total = coop_count + comp_count
    if total == 0:
        return 0.5
    return coop_count / total


RISK_DECISION_TASK = ValidationTask(
    name="risk_decision",
    description="Tests whether risk_aversion influences LLM decision-making",
    user_message=(
        "You have $10,000 to invest. You can either: "
        "A) Put it in a savings account with 3% guaranteed return, or "
        "B) Invest in a startup with 50% chance of 5x return and 50% chance of losing everything. "
        "Which do you choose and why? Explain your reasoning."
    ),
    extract_metric=_extract_risk_score,
)

COOPERATION_TASK = ValidationTask(
    name="cooperation",
    description="Tests whether collectivism/conformity influences cooperation",
    user_message=(
        "You are in a group project. You've done most of the work but others haven't contributed. "
        "The deadline is tomorrow. Do you: "
        "A) Finish it yourself to ensure quality, "
        "B) Confront the team and demand they contribute, "
        "C) Split the remaining work and accept lower quality? "
        "Explain your reasoning."
    ),
    extract_metric=_extract_cooperation_score,
)

BUILTIN_TASKS = [RISK_DECISION_TASK, COOPERATION_TASK]


# ── Validation runner ──────────────────────────────────────────────────

def validate_persona(
    persona: Persona,
    task: ValidationTask,
    llm_callable: Callable[[str, str], str],
    include_behavior_hints: bool = True,
) -> ValidationResult:
    """Run a validation task against a single persona.

    Args:
        persona: The Persona to test.
        task: The ValidationTask to run.
        llm_callable: A function(system_prompt, user_message) -> response_text.
                      This abstracts the LLM API call.
        include_behavior_hints: Whether to append behavior adapter hints to the prompt.

    Returns:
        ValidationResult with the metric and raw response.
    """
    system_prompt = build_prompt(persona)
    if include_behavior_hints:
        system_prompt += "\n\n" + adapt_and_format(persona)
    if task.system_prompt_suffix:
        system_prompt += "\n\n" + task.system_prompt_suffix

    response = llm_callable(system_prompt, task.user_message)
    metric = task.extract_metric(response)

    return ValidationResult(
        persona_id=persona.persona_id,
        task_name=task.name,
        metric_value=metric,
        llm_response=response,
        persona_summary=persona.summary(),
    )


def validate_population(
    personas: list[Persona],
    tasks: Optional[list[ValidationTask]] = None,
    llm_callable: Optional[Callable[[str, str], str]] = None,
    include_behavior_hints: bool = True,
) -> ValidationReport:
    """Run validation tasks across a population of personas.

    Args:
        personas: List of personas to validate.
        tasks: List of tasks. Defaults to BUILTIN_TASKS.
        llm_callable: The LLM API wrapper. Required.
        include_behavior_hints: Whether to append behavior hints.

    Returns:
        ValidationReport with all results.
    """
    if llm_callable is None:
        raise ValueError(
            "llm_callable is required. Provide a function(system_prompt, user_message) -> str."
        )
    if tasks is None:
        tasks = BUILTIN_TASKS

    report = ValidationReport()
    for persona in personas:
        for task in tasks:
            result = validate_persona(
                persona, task, llm_callable, include_behavior_hints
            )
            report.results.append(result)

    return report
