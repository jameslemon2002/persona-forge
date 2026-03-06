"""Synthetic population generation with realistic demographic distributions.

Provenance:
  Demographics — sampled from Census-derived conditional probability tables
                 (US Census PUMS 2022). Joint distributions are approximated
                 via chained conditionals: P(income|education), P(occupation|age),
                 P(marital_status|age). NOT real individual records.
  Psychology   — fully synthesized via _sampling.py pipeline.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..datasets import load_census_distributions, load_ipip_distributions
from ..schema import (
    CityType,
    Demographics,
    Education,
    Gender,
    Income,
    MaritalStatus,
    Occupation,
    Persona,
)
from ._sampling import (
    age_group,
    clamp,
    synthesize_psychology,
    weighted_choice,
)

# Default demographic marginal distributions
_AGE_MEAN = 40
_AGE_STD = 15
_AGE_MIN = 18
_AGE_MAX = 90

_GENDER_WEIGHTS = {"male": 0.49, "female": 0.50, "non_binary": 0.008, "other": 0.002}
_EDUCATION_WEIGHTS = {
    "no_formal": 0.05,
    "primary": 0.15,
    "secondary": 0.35,
    "bachelor": 0.28,
    "master": 0.12,
    "doctorate": 0.05,
}
_INCOME_WEIGHTS = {
    "low": 0.15,
    "lower_middle": 0.25,
    "middle": 0.30,
    "upper_middle": 0.20,
    "high": 0.10,
}
_CITY_TYPE_WEIGHTS = {
    "rural": 0.20,
    "suburban": 0.30,
    "urban": 0.30,
    "metropolitan": 0.20,
}

# ── Census tables (lazy-loaded, per-country) ─────────────────────────

_census_cache: dict[str, dict] = {}


def _get_census_tables(country: Optional[str] = None) -> dict:
    key = (country or "").strip().lower() or "united states"
    if key not in _census_cache:
        _census_cache[key] = load_census_distributions(country=country)
    return _census_cache[key]


def generate_population(
    n: int = 100,
    country: Optional[str] = None,
    seed: Optional[int] = None,
    psychology: bool = True,
) -> list[Persona]:
    """Generate a synthetic population of N personas.

    Demographics are sampled from country-specific census probability tables.
    If no census data exists for the country, falls back to US tables.
    Psychological fields are fully synthesized (Hofstede-adjusted if available).

    Args:
        n: Number of personas to generate.
        country: Country name. Uses country-specific census tables if available,
                 and Hofstede dimensions for value adjustment.
        seed: Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    ipip = load_ipip_distributions()
    census = _get_census_tables(country)

    personas = []
    for _ in range(n):
        # ── Demographics (census-derived conditionals) ───────────
        age = int(clamp(rng.normal(_AGE_MEAN, _AGE_STD), _AGE_MIN, _AGE_MAX))
        gender_str = weighted_choice(rng, _GENDER_WEIGHTS)
        gender = Gender(gender_str)
        education = Education(weighted_choice(rng, _EDUCATION_WEIGHTS))

        ag = age_group(age)
        income_weights = census["income_by_education"].get(education.value, _INCOME_WEIGHTS)
        income = Income(weighted_choice(rng, income_weights))
        city_type = CityType(weighted_choice(rng, _CITY_TYPE_WEIGHTS))
        occupation = Occupation(weighted_choice(
            rng, census["occupation_by_age"].get(ag, census["occupation_by_age"]["26-40"])
        ))
        marital = MaritalStatus(weighted_choice(
            rng, census["marital_by_age"].get(ag, census["marital_by_age"]["26-40"])
        ))

        demographics = Demographics(
            age=age, gender=gender, education=education, income=income,
            country=country or "Unknown", city_type=city_type,
            occupation=occupation, marital_status=marital,
        )

        # ── Psychology (fully synthesized, optional) ─────────────
        if psychology:
            psych = synthesize_psychology(
                rng, ipip, age=age, gender=gender_str, country=country
            )
            personas.append(Persona(
                demographics=demographics,
                **psych,
                metadata={"source": "synthetic"},
                provenance={
                    "demographics_basis": "census_table",
                    "psychology_basis": "synthesized",
                },
            ))
        else:
            personas.append(Persona(
                demographics=demographics,
                metadata={"source": "synthetic"},
                provenance={
                    "demographics_basis": "census_table",
                    "psychology_basis": "skipped",
                },
            ))

    return personas
