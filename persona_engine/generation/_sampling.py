"""Shared psychological-trait synthesis pipeline.

All generation modes produce demographics differently, but share this
single pipeline for synthesizing psychological fields:
  Big Five → MBTI → Values → Behavioral Biases → Moral Foundations

Data sources (all synthesized, NOT from real individual-level data):
  - Big Five: IPIP-NEO population norms (Johnson 2014), multivariate normal
  - Moral Foundations: Hirsh et al. 2010 partial correlations from Big Five
  - Political orientation: Pew Research Center 2024 age-group distributions
  - Hofstede → Values: Hofstede Insights 6-D model (country-level aggregates)
  - Behavioral biases: weakly informative priors (no individual-level source)
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..datasets import get_hofstede_for_country, load_ipip_distributions
from ..schema import (
    BigFive,
    BehavioralBias,
    MoralFoundations,
    PoliticalOrientation,
    Values,
)

# ── Constants ────────────────────────────────────────────────────────

TRAIT_NAMES = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]

_CORRELATION_KEYS = [
    ("openness", "conscientiousness"),
    ("openness", "extraversion"),
    ("openness", "agreeableness"),
    ("openness", "neuroticism"),
    ("conscientiousness", "extraversion"),
    ("conscientiousness", "agreeableness"),
    ("conscientiousness", "neuroticism"),
    ("extraversion", "agreeableness"),
    ("extraversion", "neuroticism"),
    ("agreeableness", "neuroticism"),
]


# Age → political orientation distributions (7-point scale)
# Source: Pew Research Center 2024 political ideology by age
# 18-29: 33% liberal / 35% moderate / 25% conservative
# 30-49: 32% / 30% / 33%
# 50-64: 24% / 30% / 40%
# 65+:   26% / 28% / 42%
_POLITICAL_BY_AGE = {
    "18-25": np.array([0.08, 0.15, 0.15, 0.30, 0.15, 0.12, 0.05]),
    "26-40": np.array([0.06, 0.13, 0.13, 0.28, 0.17, 0.15, 0.08]),
    "41-60": np.array([0.04, 0.10, 0.10, 0.26, 0.20, 0.20, 0.10]),
    "61+":   np.array([0.04, 0.10, 0.12, 0.24, 0.18, 0.22, 0.10]),
}
_POLITICAL_VALUES = [e.value for e in PoliticalOrientation]


# Big Five → Moral Foundations partial correlation coefficients
# Source: Hirsh et al. 2010 "Compassionate Liberals and Polite Conservatives"
# Columns: [Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism]
_B5_TO_MFT = {
    "care":      [ 0.04,  0.10,  0.05,  0.25, -0.02],
    "fairness":  [ 0.20,  0.05,  0.05,  0.15, -0.05],
    "loyalty":   [-0.10,  0.15,  0.05,  0.10,  0.05],
    "authority": [-0.15,  0.18,  0.02,  0.05,  0.08],
    "purity":    [-0.30,  0.12,  0.00, -0.05,  0.10],
}


# ── Helpers ──────────────────────────────────────────────────────────

def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def age_group(age: int) -> str:
    if age <= 25:
        return "18-25"
    if age <= 40:
        return "26-40"
    if age <= 60:
        return "41-60"
    return "61+"


def weighted_choice(rng: np.random.Generator, weights: dict[str, float]) -> str:
    items = list(weights.keys())
    probs = np.array(list(weights.values()), dtype=float)
    probs /= probs.sum()
    return str(rng.choice(items, p=probs))


# ── Big Five ─────────────────────────────────────────────────────────

def build_covariance_matrix(dist: dict, correlations: dict) -> np.ndarray:
    """Build a 5×5 covariance matrix from per-trait stds and inter-trait correlations."""
    stds = np.array([dist[t]["std"] for t in TRAIT_NAMES])
    corr = np.eye(5)
    trait_idx = {t: i for i, t in enumerate(TRAIT_NAMES)}
    for t1, t2 in _CORRELATION_KEYS:
        key = f"{t1}_{t2}"
        r = correlations.get(key, 0.0)
        i, j = trait_idx[t1], trait_idx[t2]
        corr[i, j] = r
        corr[j, i] = r
    return np.outer(stds, stds) * corr


def sample_big5(
    rng: np.random.Generator,
    ipip: dict,
    gender: Optional[str] = None,
    age: Optional[int] = None,
) -> BigFive:
    """Sample Big Five traits using multivariate normal with inter-trait correlations.

    Source: IPIP-NEO population norms (Johnson 2014), conditioned on age/gender.
    """
    if age is not None:
        group = age_group(age)
        dist = ipip.get("by_age_group", {}).get(group, ipip["global"])
    elif gender and gender in ipip.get("by_gender", {}):
        dist = ipip["by_gender"][gender]
    else:
        dist = ipip["global"]

    means = np.array([dist[t]["mean"] for t in TRAIT_NAMES])
    correlations = ipip.get("correlations", {})
    cov = build_covariance_matrix(dist, correlations)
    sample = rng.multivariate_normal(means, cov)

    traits = {t: clamp(sample[i]) for i, t in enumerate(TRAIT_NAMES)}
    return BigFive(**traits)


# ── Political orientation ────────────────────────────────────────────

def sample_political(rng: np.random.Generator, age: int = 40) -> PoliticalOrientation:
    """Sample political orientation from age-specific distributions.

    Source: Pew Research Center 2024.
    """
    ag = age_group(age)
    weights = _POLITICAL_BY_AGE[ag].copy()
    weights /= weights.sum()
    return PoliticalOrientation(str(rng.choice(_POLITICAL_VALUES, p=weights)))


# ── Values ───────────────────────────────────────────────────────────

def hofstede_to_values(hofstede: dict[str, float], rng: np.random.Generator) -> dict:
    """Convert Hofstede country-level dimensions to individual-level value parameters.

    Source: Hofstede Insights 6-D model (country-level cultural aggregates).
    Note: This is ecological-level data applied to individuals — an approximation.
    """
    individualism = hofstede.get("individualism", 50)
    uncertainty = hofstede.get("uncertainty_avoidance", 50)
    masculinity = hofstede.get("masculinity", 50)
    indulgence = hofstede.get("indulgence", 50)
    long_term = hofstede.get("long_term_orientation", 50)
    noise = 0.08

    return {
        "collectivism": clamp((100 - individualism) / 100 + rng.normal(0, noise)),
        "risk_aversion": clamp(uncertainty / 100 + rng.normal(0, noise)),
        "religiosity": clamp((100 - indulgence) / 100 + rng.normal(0, noise)),
        "trust_in_people": clamp(individualism / 100 * 0.7 + 0.15 + rng.normal(0, noise)),
        "env_priority": clamp(long_term / 100 * 0.7 + 0.15 + rng.normal(0, noise)),
        "gender_equality": clamp((100 - masculinity) / 100 + rng.normal(0, noise)),
        "immigration_openness": clamp(individualism / 100 * 0.6 + 0.2 + rng.normal(0, noise)),
    }


def sample_values(
    rng: np.random.Generator,
    age: int = 40,
    country: Optional[str] = None,
) -> Values:
    """Sample a complete Values object, optionally Hofstede-adjusted.

    Fields are ALL synthesized — no individual-level empirical source.
    """
    political = sample_political(rng, age=age)

    if country:
        hofstede = get_hofstede_for_country(country)
    else:
        hofstede = None

    if hofstede:
        hof = hofstede_to_values(hofstede, rng)
        return Values(political_orientation=political, **hof)
    else:
        noise = 0.15
        return Values(
            political_orientation=political,
            risk_aversion=clamp(rng.normal(0.50, noise)),
            collectivism=clamp(rng.normal(0.50, noise)),
            religiosity=clamp(rng.normal(0.50, noise)),
            trust_in_people=clamp(rng.normal(0.50, noise)),
            env_priority=clamp(rng.normal(0.50, noise)),
            gender_equality=clamp(rng.normal(0.50, noise)),
            immigration_openness=clamp(rng.normal(0.50, noise)),
        )


# ── Behavioral biases ───────────────────────────────────────────────

def sample_biases(rng: np.random.Generator) -> BehavioralBias:
    """Sample behavioral biases from weakly informative priors.

    No individual-level empirical source — population-level estimates.
    """
    return BehavioralBias(
        confirmation_bias=clamp(rng.normal(0.55, 0.15)),
        conformity=clamp(rng.normal(0.50, 0.15)),
        trust_in_authority=clamp(rng.normal(0.50, 0.15)),
    )


# ── Moral foundations ────────────────────────────────────────────────

def sample_moral_foundations(
    rng: np.random.Generator,
    personality: BigFive,
    collectivism: float,
    religiosity: float,
    trust_in_authority: float,
) -> MoralFoundations:
    """Sample moral foundations using Hirsh et al. 2010 Big Five correlations.

    Formula: mf = 0.50 + Σ(β_i × (big5_i − 0.5)) + value_adjustment + noise
    Source: Hirsh et al. 2010, partial correlations (synthesized, not measured).
    """
    big5_vec = np.array([
        personality.openness, personality.conscientiousness,
        personality.extraversion, personality.agreeableness,
        personality.neuroticism,
    ])
    big5_centered = big5_vec - 0.5

    results = {}
    for mf_name, betas in _B5_TO_MFT.items():
        val = 0.50 + np.dot(betas, big5_centered) + rng.normal(0, 0.12)
        results[mf_name] = val

    results["purity"] += 0.20 * (religiosity - 0.5)
    results["loyalty"] += 0.20 * (collectivism - 0.5)
    results["authority"] += 0.15 * (trust_in_authority - 0.5)

    return MoralFoundations(**{k: clamp(v) for k, v in results.items()})


# ── Full psychological profile ───────────────────────────────────────

def synthesize_psychology(
    rng: np.random.Generator,
    ipip: dict,
    age: int,
    gender: Optional[str] = None,
    country: Optional[str] = None,
) -> dict:
    """Synthesize all psychological fields from demographic priors.

    Returns a dict with keys: personality, mbti, values, behavioral_bias,
    moral_foundations. ALL fields are synthesized (not from real individual data).

    This is the single shared pipeline used by all generation modes.
    """
    personality = sample_big5(rng, ipip, gender=gender, age=age)
    values = sample_values(rng, age=age, country=country)
    bias = sample_biases(rng)
    moral = sample_moral_foundations(
        rng, personality, values.collectivism, values.religiosity, bias.trust_in_authority
    )

    return {
        "personality": personality,
        "values": values,
        "behavioral_bias": bias,
        "moral_foundations": moral,
    }
