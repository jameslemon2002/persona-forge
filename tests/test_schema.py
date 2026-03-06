"""Tests for persona schema models."""

import json

import pytest

from persona_engine.schema import (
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
    big5_to_mbti,
)


def _make_persona(**overrides) -> Persona:
    defaults = {
        "demographics": Demographics(
            age=30,
            gender=Gender.FEMALE,
            education=Education.BACHELOR,
            income=Income.MIDDLE,
            country="Brazil",
            city_type=CityType.METROPOLITAN,
            occupation=Occupation.PROFESSIONAL,
            marital_status=MaritalStatus.MARRIED,
        ),
        "personality": BigFive(
            openness=0.72,
            conscientiousness=0.48,
            extraversion=0.61,
            agreeableness=0.70,
            neuroticism=0.33,
        ),
        "mbti": MBTIType.ENFP,
        "values": Values(
            political_orientation=PoliticalOrientation.CENTER_LEFT,
            risk_aversion=0.63,
            collectivism=0.58,
            religiosity=0.30,
            trust_in_people=0.65,
            env_priority=0.70,
            gender_equality=0.75,
            immigration_openness=0.68,
        ),
        "moral_foundations": MoralFoundations(
            care=0.72,
            fairness=0.65,
            loyalty=0.45,
            authority=0.38,
            purity=0.30,
        ),
        "behavioral_bias": BehavioralBias(
            confirmation_bias=0.66,
            conformity=0.52,
            trust_in_authority=0.44,
        ),
    }
    defaults.update(overrides)
    return Persona(**defaults)


class TestPersonaCreation:
    def test_basic_creation(self):
        p = _make_persona()
        assert p.demographics.age == 30
        assert p.demographics.gender == Gender.FEMALE
        assert p.personality.openness == 0.72
        assert p.persona_id.startswith("p_")

    def test_auto_id(self):
        p1 = _make_persona()
        p2 = _make_persona()
        assert p1.persona_id != p2.persona_id

    def test_new_demographics(self):
        p = _make_persona()
        assert p.demographics.occupation == Occupation.PROFESSIONAL
        assert p.demographics.marital_status == MaritalStatus.MARRIED

    def test_demographics_defaults(self):
        d = Demographics(
            age=30, gender=Gender.MALE, education=Education.BACHELOR,
            income=Income.MIDDLE, country="US", city_type=CityType.URBAN,
        )
        assert d.occupation == Occupation.WHITE_COLLAR
        assert d.marital_status == MaritalStatus.SINGLE

    def test_summary(self):
        p = _make_persona()
        s = p.summary()
        assert "30y" in s
        assert "female" in s
        assert "Brazil" in s
        assert "professional" in s
        assert "married" in s


class TestValidation:
    def test_big5_bounds(self):
        with pytest.raises(Exception):
            BigFive(openness=1.5, conscientiousness=0.5, extraversion=0.5,
                    agreeableness=0.5, neuroticism=0.5)

    def test_big5_negative(self):
        with pytest.raises(Exception):
            BigFive(openness=-0.1, conscientiousness=0.5, extraversion=0.5,
                    agreeableness=0.5, neuroticism=0.5)

    def test_age_bounds(self):
        with pytest.raises(Exception):
            Demographics(age=-1, gender=Gender.MALE, education=Education.SECONDARY,
                         income=Income.MIDDLE, country="US", city_type=CityType.URBAN)

    def test_age_upper_bound(self):
        with pytest.raises(Exception):
            Demographics(age=121, gender=Gender.MALE, education=Education.SECONDARY,
                         income=Income.MIDDLE, country="US", city_type=CityType.URBAN)

    def test_moral_foundations_bounds(self):
        with pytest.raises(Exception):
            MoralFoundations(care=1.5, fairness=0.5, loyalty=0.5,
                             authority=0.5, purity=0.5)

    def test_values_new_fields_bounds(self):
        with pytest.raises(Exception):
            Values(
                political_orientation=PoliticalOrientation.CENTER,
                risk_aversion=0.5, collectivism=0.5,
                religiosity=1.5, trust_in_people=0.5,
                env_priority=0.5, gender_equality=0.5,
                immigration_openness=0.5,
            )


class TestMBTI:
    def test_mbti_direct_field(self):
        p = _make_persona()
        assert isinstance(p.mbti, MBTIType)
        assert p.mbti == MBTIType.ENFP

    def test_mbti_custom(self):
        p = _make_persona(mbti=MBTIType.INTJ)
        assert p.mbti == MBTIType.INTJ

    def test_big5_to_mbti_helper(self):
        big5 = BigFive(
            openness=0.80, conscientiousness=0.70,
            extraversion=0.30, agreeableness=0.30, neuroticism=0.40,
        )
        assert big5_to_mbti(big5) == MBTIType.INTJ

    def test_mbti_serialized(self):
        p = _make_persona()
        d = p.model_dump()
        assert d["mbti"] == "ENFP"


class TestSerialization:
    def test_to_dict(self):
        p = _make_persona()
        d = p.model_dump()
        assert d["demographics"]["age"] == 30
        assert d["personality"]["openness"] == 0.72
        assert d["moral_foundations"]["care"] == 0.72

    def test_to_json_roundtrip(self):
        p = _make_persona()
        json_str = p.model_dump_json()
        data = json.loads(json_str)
        p2 = Persona.model_validate(data)
        assert p2.demographics.age == p.demographics.age
        assert p2.personality.openness == p.personality.openness
        assert p2.moral_foundations.care == p.moral_foundations.care

    def test_json_mode(self):
        p = _make_persona()
        d = p.model_dump(mode="json")
        assert isinstance(d["demographics"]["gender"], str)

    def test_new_values_in_dict(self):
        p = _make_persona()
        d = p.model_dump()
        assert d["values"]["religiosity"] == 0.30
        assert d["values"]["trust_in_people"] == 0.65
        assert d["values"]["env_priority"] == 0.70
        assert d["values"]["gender_equality"] == 0.75
        assert d["values"]["immigration_openness"] == 0.68

    def test_new_demographics_in_dict(self):
        p = _make_persona()
        d = p.model_dump()
        assert d["demographics"]["occupation"] == "professional"
        assert d["demographics"]["marital_status"] == "married"


class TestDemographicsOnlyPersona:
    def test_create_without_psychology(self):
        p = Persona(
            demographics=Demographics(
                age=25, gender=Gender.MALE, education=Education.BACHELOR,
                income=Income.MIDDLE, country="UK", city_type=CityType.URBAN,
            ),
        )
        assert p.demographics.age == 25
        assert p.personality is None
        assert p.mbti is None
        assert p.values is None
        assert p.moral_foundations is None
        assert p.behavioral_bias is None

    def test_has_psychology_false(self):
        p = Persona(
            demographics=Demographics(
                age=25, gender=Gender.MALE, education=Education.BACHELOR,
                income=Income.MIDDLE, country="UK", city_type=CityType.URBAN,
            ),
        )
        assert not p.has_psychology()

    def test_has_psychology_true(self):
        p = _make_persona()
        assert p.has_psychology()

    def test_demographics_only_serialization(self):
        p = Persona(
            demographics=Demographics(
                age=25, gender=Gender.MALE, education=Education.BACHELOR,
                income=Income.MIDDLE, country="UK", city_type=CityType.URBAN,
            ),
        )
        d = p.model_dump(mode="json")
        assert d["demographics"]["age"] == 25
        assert d["personality"] is None
        p2 = Persona.model_validate(d)
        assert p2.demographics.age == 25
        assert p2.personality is None
