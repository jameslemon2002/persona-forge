"""Survey-based persona generation from WVS or custom CSV data.

Provenance:
  Demographics — from survey respondent records (real if survey is real).
  Personality  — estimated from survey proxies (NOT measured Big Five).
  Values       — directly from survey columns (real, if present).
  MFT / Biases — estimated from personality/values proxies (synthesized).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..schema import (
    BigFive,
    BehavioralBias,
    CityType,
    Demographics,
    Education,
    Gender,
    Income,
    MaritalStatus,
    MoralFoundations,
    Occupation,
    Persona,
    PoliticalOrientation,
    Values,
)

# Default column mapping for WVS-style data
DEFAULT_WVS_MAPPING: dict[str, str] = {
    "age": "age",
    "gender": "gender",
    "education": "education",
    "income": "income_level",
    "country": "country",
    "city_type": "city_type",
    "political_scale": "political_scale",
    "trust_people": "trust_people",
    "religious_importance": "religious_importance",
    "life_satisfaction": "life_satisfaction",
    "env_vs_economy": "env_vs_economy",
    "gender_equality": "gender_equality",
    "immigration_attitude": "immigration_attitude",
    "occupation": "occupation",
    "marital_status": "marital_status",
}

_GENDER_MAP = {
    "male": Gender.MALE, "female": Gender.FEMALE,
    "non_binary": Gender.NON_BINARY, "other": Gender.OTHER,
}
_EDUCATION_MAP = {
    "no_formal": Education.NO_FORMAL, "none": Education.NO_FORMAL,
    "primary": Education.PRIMARY, "secondary": Education.SECONDARY,
    "high_school": Education.SECONDARY, "bachelor": Education.BACHELOR,
    "bachelors": Education.BACHELOR, "master": Education.MASTER,
    "masters": Education.MASTER, "doctorate": Education.DOCTORATE,
    "phd": Education.DOCTORATE,
}
_INCOME_MAP = {
    "low": Income.LOW, "lower_middle": Income.LOWER_MIDDLE,
    "middle": Income.MIDDLE, "upper_middle": Income.UPPER_MIDDLE,
    "high": Income.HIGH,
}
_CITY_TYPE_MAP = {
    "rural": CityType.RURAL, "suburban": CityType.SUBURBAN,
    "urban": CityType.URBAN, "metropolitan": CityType.METROPOLITAN,
}
_OCCUPATION_MAP = {
    "unemployed": Occupation.UNEMPLOYED, "student": Occupation.STUDENT,
    "blue_collar": Occupation.BLUE_COLLAR, "service": Occupation.SERVICE,
    "white_collar": Occupation.WHITE_COLLAR, "professional": Occupation.PROFESSIONAL,
    "management": Occupation.MANAGEMENT, "self_employed": Occupation.SELF_EMPLOYED,
    "retired": Occupation.RETIRED, "homemaker": Occupation.HOMEMAKER,
    "military": Occupation.MILITARY,
}
_MARITAL_STATUS_MAP = {
    "single": MaritalStatus.SINGLE, "never_married": MaritalStatus.SINGLE,
    "married": MaritalStatus.MARRIED, "divorced": MaritalStatus.DIVORCED,
    "separated": MaritalStatus.DIVORCED, "widowed": MaritalStatus.WIDOWED,
    "partnered": MaritalStatus.PARTNERED, "cohabiting": MaritalStatus.PARTNERED,
}


def _safe_enum_lookup(value: Any, mapping: dict, default: Any) -> Any:
    if pd.isna(value):
        return default
    key = str(value).strip().lower().replace(" ", "_")
    return mapping.get(key, default)


def _political_from_scale(scale_value: Any) -> PoliticalOrientation:
    if pd.isna(scale_value):
        return PoliticalOrientation.CENTER
    v = int(scale_value)
    if v <= 2:
        return PoliticalOrientation.FAR_LEFT
    if v == 3:
        return PoliticalOrientation.LEFT
    if v == 4:
        return PoliticalOrientation.CENTER_LEFT
    if v == 5:
        return PoliticalOrientation.CENTER
    if v == 6:
        return PoliticalOrientation.CENTER_RIGHT
    if v <= 8:
        return PoliticalOrientation.RIGHT
    return PoliticalOrientation.FAR_RIGHT


def _scale_to_01(value: Any, scale_max: int = 10) -> float:
    if pd.isna(value):
        return 0.5
    return max(0.0, min(1.0, float(value) / scale_max))


def _estimate_big5_from_survey(row: pd.Series, mapping: dict[str, str]) -> BigFive:
    """Estimate Big Five from WVS-style proxies. NOT real personality measurement."""
    env = _scale_to_01(row.get(mapping.get("env_vs_economy", ""), None))
    immigration = _scale_to_01(row.get(mapping.get("immigration_attitude", ""), None))
    trust = _scale_to_01(row.get(mapping.get("trust_people", ""), None))
    life_sat = _scale_to_01(row.get(mapping.get("life_satisfaction", ""), None))
    gender_eq = _scale_to_01(row.get(mapping.get("gender_equality", ""), None))

    return BigFive(
        openness=max(0.0, min(1.0, (env + immigration) / 2)),
        conscientiousness=max(0.0, min(1.0, life_sat * 0.8 + 0.1)),
        extraversion=max(0.0, min(1.0, trust * 0.9 + 0.05)),
        agreeableness=max(0.0, min(1.0, (gender_eq + immigration) / 2)),
        neuroticism=max(0.0, min(1.0, 1.0 - life_sat * 0.8 - 0.1)),
    )


def from_survey(
    path: Optional[str | Path] = None,
    column_mapping: Optional[dict[str, str]] = None,
    n: Optional[int] = None,
    seed: Optional[int] = None,
    psychology: bool = True,
) -> list[Persona]:
    """Generate personas from survey data (WVS or custom CSV).

    Demographics and values come from actual survey responses (real).
    Personality, MFT, and biases are estimated from proxies (synthesized).

    Args:
        path: Path to CSV. None uses bundled WVS sample.
        column_mapping: Custom column name mapping.
        n: Sample size (None = all rows).
        seed: Random seed.
        psychology: If False, skip psychological field synthesis (demographics only).
    """
    if path is None:
        from ..datasets import load_wvs_sample
        df = load_wvs_sample()
    else:
        df = pd.read_csv(path)

    mapping = column_mapping or DEFAULT_WVS_MAPPING

    if n is not None and n < len(df):
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(df), size=n, replace=False)
        df = df.iloc[indices].reset_index(drop=True)

    personas = []
    for _, row in df.iterrows():
        # ── Demographics (from survey — real if data is real) ────
        age_val = row.get(mapping.get("age", "age"), 30)
        age = int(age_val) if not pd.isna(age_val) else 30

        gender = _safe_enum_lookup(row.get(mapping.get("gender", "gender")), _GENDER_MAP, Gender.OTHER)
        education = _safe_enum_lookup(row.get(mapping.get("education", "education")), _EDUCATION_MAP, Education.SECONDARY)
        income = _safe_enum_lookup(row.get(mapping.get("income", "income")), _INCOME_MAP, Income.MIDDLE)
        country_val = row.get(mapping.get("country", "country"), "Unknown")
        country = str(country_val) if not pd.isna(country_val) else "Unknown"
        city_type = _safe_enum_lookup(row.get(mapping.get("city_type", "city_type")), _CITY_TYPE_MAP, CityType.URBAN)
        occupation = _safe_enum_lookup(row.get(mapping.get("occupation", "occupation")), _OCCUPATION_MAP, None)
        marital_status = _safe_enum_lookup(row.get(mapping.get("marital_status", "marital_status")), _MARITAL_STATUS_MAP, None)

        if occupation is None:
            if age <= 24:
                occupation = Occupation.STUDENT
            elif age >= 65:
                occupation = Occupation.RETIRED
            else:
                occupation = Occupation.WHITE_COLLAR
        if marital_status is None:
            if age <= 25:
                marital_status = MaritalStatus.SINGLE
            else:
                marital_status = MaritalStatus.MARRIED

        demographics = Demographics(
            age=age, gender=gender, education=education, income=income,
            country=country, city_type=city_type,
            occupation=occupation, marital_status=marital_status,
        )

        respondent_id = row.get("respondent_id", None)
        metadata: dict[str, Any] = {"source": "survey"}
        if respondent_id is not None and not pd.isna(respondent_id):
            metadata["respondent_id"] = int(respondent_id)

        if psychology:
            # ── Personality (estimated from survey proxies — synthesized) ──
            personality = _estimate_big5_from_survey(row, mapping)

            # ── Values (from survey columns — real where data exists) ──
            political = _political_from_scale(row.get(mapping.get("political_scale", "political_scale")))
            trust_val = _scale_to_01(row.get(mapping.get("trust_people", "trust_people")))
            religious_val = _scale_to_01(row.get(mapping.get("religious_importance", "religious_importance")))
            env_val = _scale_to_01(row.get(mapping.get("env_vs_economy", "env_vs_economy")))
            gender_eq_val = _scale_to_01(row.get(mapping.get("gender_equality", "gender_equality")))
            immigration_val = _scale_to_01(row.get(mapping.get("immigration_attitude", "immigration_attitude")))

            values = Values(
                political_orientation=political,
                risk_aversion=max(0.0, min(1.0, religious_val * 0.6 + 0.2)),
                collectivism=max(0.0, min(1.0, 1.0 - trust_val * 0.5 - 0.1)),
                religiosity=religious_val,
                trust_in_people=trust_val,
                env_priority=env_val,
                gender_equality=gender_eq_val,
                immigration_openness=immigration_val,
            )

            # ── Biases (estimated — synthesized) ─────────────────────
            bias = BehavioralBias(
                confirmation_bias=max(0.0, min(1.0, 0.55 + (1.0 - trust_val) * 0.2)),
                conformity=max(0.0, min(1.0, religious_val * 0.4 + 0.3)),
                trust_in_authority=max(0.0, min(1.0, religious_val * 0.5 + 0.2)),
            )

            # ── Moral foundations (estimated from proxies — synthesized) ──
            moral = MoralFoundations(
                care=max(0.0, min(1.0, personality.agreeableness * 0.7 + 0.15)),
                fairness=max(0.0, min(1.0, personality.openness * 0.6 + 0.2)),
                loyalty=max(0.0, min(1.0, values.collectivism * 0.7 + 0.15)),
                authority=max(0.0, min(1.0, bias.trust_in_authority * 0.6 + 0.2)),
                purity=max(0.0, min(1.0, religious_val * 0.7 + 0.15)),
            )

            personas.append(Persona(
                demographics=demographics,
                personality=personality,
                mbti=None,
                values=values,
                moral_foundations=moral,
                behavioral_bias=bias,
                metadata=metadata,
                provenance={
                    "demographics_basis": "real",
                    "values_basis": "real",
                    "personality_basis": "survey_proxy",
                    "moral_foundations_basis": "synthesized",
                    "behavioral_bias_basis": "synthesized",
                },
            ))
        else:
            personas.append(Persona(
                demographics=demographics,
                metadata=metadata,
                provenance={
                    "demographics_basis": "real",
                    "psychology_basis": "skipped",
                },
            ))

    return personas
