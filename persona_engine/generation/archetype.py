"""Archetype-based persona generation.

Provenance:
  Demographics — sampled from archetype-defined distributions (hand-authored).
  Personality  — sampled from archetype-defined ranges (hand-authored).
  Values       — sampled from archetype-defined ranges (hand-authored).
  MFT / Biases — sampled from archetype-defined ranges (hand-authored).
  ALL fields are designer-specified, NOT empirical.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..datasets import load_archetypes
from ..schema import (
    BigFive,
    BehavioralBias,
    CityType,
    Demographics,
    Education,
    Gender,
    Income,
    MaritalStatus,
    MBTIType,
    MoralFoundations,
    Occupation,
    Persona,
    PoliticalOrientation,
    Values,
)


def _weighted_choice(rng: np.random.Generator, weights: dict[str, float]) -> str:
    items = list(weights.keys())
    probs = np.array(list(weights.values()), dtype=float)
    probs /= probs.sum()
    return str(rng.choice(items, p=probs))


def _sample_range(rng: np.random.Generator, bounds: list[float], noise: float = 0.0) -> float:
    lo, hi = bounds
    value = rng.uniform(lo, hi)
    if noise > 0:
        value += rng.normal(0, noise * (hi - lo))
    return max(0.0, min(1.0, value))


def from_archetype(
    name: str,
    n: int = 1,
    noise: float = 0.1,
    seed: Optional[int] = None,
    custom_archetypes: Optional[dict[str, Any]] = None,
    psychology: bool = True,
) -> list[Persona]:
    """Generate personas from a named archetype.

    All fields come from hand-authored archetype definitions (archetypes.json).
    Nothing is empirically grounded — this mode is for scenario design.

    Args:
        name: Archetype name (e.g., 'urban_progressive').
        n: Number of personas to generate.
        noise: Random noise amount (0.0–1.0).
        seed: Random seed.
        custom_archetypes: Additional archetype definitions.
        psychology: If False, skip psychological fields (demographics only).
    """
    all_archetypes = load_archetypes()
    if custom_archetypes:
        all_archetypes.update(custom_archetypes)

    if name not in all_archetypes:
        available = ", ".join(sorted(all_archetypes.keys()))
        raise ValueError(f"Unknown archetype '{name}'. Available: {available}")

    spec = all_archetypes[name]
    rng = np.random.default_rng(seed)
    personas = []

    for _ in range(n):
        demo_spec = spec["demographics"]
        age_lo, age_hi = demo_spec["age"]
        age = int(rng.integers(age_lo, age_hi + 1))

        gender = Gender(_weighted_choice(rng, demo_spec["gender_weights"]))
        education = Education(_weighted_choice(rng, demo_spec["education_weights"]))
        income = Income(_weighted_choice(rng, demo_spec["income_weights"]))
        city_type = CityType(_weighted_choice(rng, demo_spec["city_type_weights"]))

        occ_weights = demo_spec.get("occupation_weights", {"white_collar": 0.5, "service": 0.3, "blue_collar": 0.2})
        occupation = Occupation(_weighted_choice(rng, occ_weights))
        mar_weights = demo_spec.get("marital_status_weights", {"single": 0.4, "married": 0.4, "partnered": 0.2})
        marital_status = MaritalStatus(_weighted_choice(rng, mar_weights))

        demographics = Demographics(
            age=age, gender=gender, education=education, income=income,
            country="Unspecified", city_type=city_type,
            occupation=occupation, marital_status=marital_status,
        )

        if psychology:
            p_spec = spec["personality"]
            personality = BigFive(
                openness=_sample_range(rng, p_spec["openness"], noise),
                conscientiousness=_sample_range(rng, p_spec["conscientiousness"], noise),
                extraversion=_sample_range(rng, p_spec["extraversion"], noise),
                agreeableness=_sample_range(rng, p_spec["agreeableness"], noise),
                neuroticism=_sample_range(rng, p_spec["neuroticism"], noise),
            )

            v_spec = spec["values"]
            political = PoliticalOrientation(_weighted_choice(rng, v_spec["political_orientation_weights"]))
            values = Values(
                political_orientation=political,
                risk_aversion=_sample_range(rng, v_spec["risk_aversion"], noise),
                collectivism=_sample_range(rng, v_spec["collectivism"], noise),
                religiosity=_sample_range(rng, v_spec["religiosity"], noise),
                trust_in_people=_sample_range(rng, v_spec["trust_in_people"], noise),
                env_priority=_sample_range(rng, v_spec["env_priority"], noise),
                gender_equality=_sample_range(rng, v_spec["gender_equality"], noise),
                immigration_openness=_sample_range(rng, v_spec["immigration_openness"], noise),
            )

            m_spec = spec["moral_foundations"]
            moral = MoralFoundations(
                care=_sample_range(rng, m_spec["care"], noise),
                fairness=_sample_range(rng, m_spec["fairness"], noise),
                loyalty=_sample_range(rng, m_spec["loyalty"], noise),
                authority=_sample_range(rng, m_spec["authority"], noise),
                purity=_sample_range(rng, m_spec["purity"], noise),
            )

            b_spec = spec["behavioral_bias"]
            bias = BehavioralBias(
                confirmation_bias=_sample_range(rng, b_spec["confirmation_bias"], noise),
                conformity=_sample_range(rng, b_spec["conformity"], noise),
                trust_in_authority=_sample_range(rng, b_spec["trust_in_authority"], noise),
            )

            mbti_spec = spec.get("mbti")
            if mbti_spec:
                mbti = MBTIType(rng.choice(mbti_spec) if isinstance(mbti_spec, list) else mbti_spec)
            else:
                mbti = None

            personas.append(Persona(
                demographics=demographics,
                personality=personality,
                mbti=mbti,
                values=values,
                moral_foundations=moral,
                behavioral_bias=bias,
                metadata={"source": "archetype", "archetype": name},
                provenance={
                    "demographics_basis": "hand_authored",
                    "psychology_basis": "hand_authored",
                },
            ))
        else:
            personas.append(Persona(
                demographics=demographics,
                metadata={"source": "archetype", "archetype": name},
                provenance={
                    "demographics_basis": "hand_authored",
                    "psychology_basis": "skipped",
                },
            ))

    return personas
