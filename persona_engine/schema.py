"""Structured persona models for LLM agent social simulations."""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    NON_BINARY = "non_binary"
    OTHER = "other"


class Education(str, Enum):
    NO_FORMAL = "no_formal"
    PRIMARY = "primary"
    SECONDARY = "secondary"
    BACHELOR = "bachelor"
    MASTER = "master"
    DOCTORATE = "doctorate"


class Income(str, Enum):
    LOW = "low"
    LOWER_MIDDLE = "lower_middle"
    MIDDLE = "middle"
    UPPER_MIDDLE = "upper_middle"
    HIGH = "high"


class CityType(str, Enum):
    RURAL = "rural"
    SUBURBAN = "suburban"
    URBAN = "urban"
    METROPOLITAN = "metropolitan"


class Occupation(str, Enum):
    UNEMPLOYED = "unemployed"
    STUDENT = "student"
    BLUE_COLLAR = "blue_collar"
    SERVICE = "service"
    WHITE_COLLAR = "white_collar"
    PROFESSIONAL = "professional"
    MANAGEMENT = "management"
    SELF_EMPLOYED = "self_employed"
    RETIRED = "retired"
    HOMEMAKER = "homemaker"
    MILITARY = "military"


class MaritalStatus(str, Enum):
    SINGLE = "single"
    MARRIED = "married"
    DIVORCED = "divorced"
    WIDOWED = "widowed"
    PARTNERED = "partnered"


class PoliticalOrientation(str, Enum):
    FAR_LEFT = "far_left"
    LEFT = "left"
    CENTER_LEFT = "center_left"
    CENTER = "center"
    CENTER_RIGHT = "center_right"
    RIGHT = "right"
    FAR_RIGHT = "far_right"


class MBTIType(str, Enum):
    """Myers-Briggs Type Indicator — 16 personality types."""

    INTJ = "INTJ"
    INTP = "INTP"
    ENTJ = "ENTJ"
    ENTP = "ENTP"
    INFJ = "INFJ"
    INFP = "INFP"
    ENFJ = "ENFJ"
    ENFP = "ENFP"
    ISTJ = "ISTJ"
    ISFJ = "ISFJ"
    ESTJ = "ESTJ"
    ESFJ = "ESFJ"
    ISTP = "ISTP"
    ISFP = "ISFP"
    ESTP = "ESTP"
    ESFP = "ESFP"


class Demographics(BaseModel):
    """Demographic attributes of a persona."""

    age: int = Field(ge=0, le=120)
    gender: Gender
    education: Education
    income: Income
    country: str
    city_type: Optional[CityType] = None
    occupation: Occupation = Occupation.WHITE_COLLAR
    marital_status: MaritalStatus = MaritalStatus.SINGLE


class BigFive(BaseModel):
    """Big Five personality traits, each scored 0.0 to 1.0."""

    openness: float = Field(ge=0.0, le=1.0)
    conscientiousness: float = Field(ge=0.0, le=1.0)
    extraversion: float = Field(ge=0.0, le=1.0)
    agreeableness: float = Field(ge=0.0, le=1.0)
    neuroticism: float = Field(ge=0.0, le=1.0)


class MoralFoundations(BaseModel):
    """Haidt's Moral Foundations Theory, each scored 0.0 to 1.0."""

    care: float = Field(ge=0.0, le=1.0)
    fairness: float = Field(ge=0.0, le=1.0)
    loyalty: float = Field(ge=0.0, le=1.0)
    authority: float = Field(ge=0.0, le=1.0)
    purity: float = Field(ge=0.0, le=1.0)


class Values(BaseModel):
    """Value orientations and attitudes."""

    political_orientation: PoliticalOrientation
    risk_aversion: float = Field(ge=0.0, le=1.0)
    collectivism: float = Field(ge=0.0, le=1.0)
    religiosity: float = Field(ge=0.0, le=1.0)
    trust_in_people: float = Field(ge=0.0, le=1.0)
    env_priority: float = Field(ge=0.0, le=1.0)
    gender_equality: float = Field(ge=0.0, le=1.0)
    immigration_openness: float = Field(ge=0.0, le=1.0)


class BehavioralBias(BaseModel):
    """Cognitive and social biases."""

    confirmation_bias: float = Field(ge=0.0, le=1.0)
    conformity: float = Field(ge=0.0, le=1.0)
    trust_in_authority: float = Field(ge=0.0, le=1.0)


def big5_to_mbti(big5: BigFive) -> MBTIType:
    """Derive MBTI type from Big Five traits.

    Mapping based on established Big Five - MBTI correlations:
      E/I <- extraversion (threshold 0.5)
      N/S <- openness (threshold 0.5)
      T/F <- agreeableness (threshold 0.5)
      J/P <- conscientiousness (threshold 0.5)
    """
    e_i = "E" if big5.extraversion >= 0.5 else "I"
    n_s = "N" if big5.openness >= 0.5 else "S"
    t_f = "F" if big5.agreeableness >= 0.5 else "T"
    j_p = "J" if big5.conscientiousness >= 0.5 else "P"
    return MBTIType(f"{e_i}{n_s}{t_f}{j_p}")


class FieldProvenance(str, Enum):
    """How a persona field was obtained."""

    REAL = "real"                   # From real individual-level data (census record, survey response)
    CENSUS_TABLE = "census_table"   # Sampled from census-derived probability tables (aggregate)
    SURVEY_PROXY = "survey_proxy"   # Estimated from survey proxies (not directly measured)
    SYNTHESIZED = "synthesized"     # Generated from statistical models / priors
    HAND_AUTHORED = "hand_authored" # Manually defined (archetype templates)


class Persona(BaseModel):
    """A complete structured persona for LLM agent simulation.

    The `provenance` field tracks how each component was obtained:
      - demographics_basis: how demographic fields were sourced
      - psychology_basis: how psychological fields were sourced
    This lets downstream users know what's grounded in real data vs synthesized.
    """

    persona_id: str = Field(default_factory=lambda: f"p_{uuid.uuid4().hex[:8]}")
    demographics: Demographics
    personality: Optional[BigFive] = None
    mbti: Optional[MBTIType] = None
    values: Optional[Values] = None
    moral_foundations: Optional[MoralFoundations] = None
    behavioral_bias: Optional[BehavioralBias] = None
    metadata: Optional[dict] = None
    provenance: Optional[dict[str, str]] = Field(
        default=None,
        description="Tracks data origin per field group: demographics_basis, psychology_basis",
    )

    def has_psychology(self) -> bool:
        """Check whether this persona has synthesized psychological fields."""
        return self.personality is not None

    def summary(self) -> str:
        """Return a one-line summary of this persona."""
        d = self.demographics
        base = (
            f"[{self.persona_id}] {d.age}y {d.gender.value} "
            f"{d.occupation.value} {d.marital_status.value} "
            f"{d.education.value} from {d.country}"
            + (f" ({d.city_type.value})" if d.city_type else "")
        )
        if self.mbti:
            base += f" {self.mbti.value}"
        return base
