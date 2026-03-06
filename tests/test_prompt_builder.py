"""Tests for prompt builder."""

from persona_engine.output.prompt_builder import build_prompt, build_prompts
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
)


def _make_persona() -> Persona:
    return Persona(
        demographics=Demographics(
            age=34,
            gender=Gender.FEMALE,
            education=Education.BACHELOR,
            income=Income.MIDDLE,
            country="Brazil",
            city_type=CityType.METROPOLITAN,
            occupation=Occupation.PROFESSIONAL,
            marital_status=MaritalStatus.MARRIED,
        ),
        personality=BigFive(
            openness=0.72,
            conscientiousness=0.48,
            extraversion=0.61,
            agreeableness=0.70,
            neuroticism=0.33,
        ),
        mbti=MBTIType.ENFP,
        values=Values(
            political_orientation=PoliticalOrientation.CENTER_LEFT,
            risk_aversion=0.63,
            collectivism=0.58,
            religiosity=0.30,
            trust_in_people=0.65,
            env_priority=0.70,
            gender_equality=0.75,
            immigration_openness=0.68,
        ),
        moral_foundations=MoralFoundations(
            care=0.72,
            fairness=0.65,
            loyalty=0.45,
            authority=0.38,
            purity=0.30,
        ),
        behavioral_bias=BehavioralBias(
            confirmation_bias=0.66,
            conformity=0.52,
            trust_in_authority=0.44,
        ),
    )


class TestNarrativePrompt:
    def test_contains_demographics(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "34" in prompt
        assert "female" in prompt
        assert "Brazil" in prompt

    def test_contains_personality_descriptions(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "open" in prompt.lower()

    def test_contains_political(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "center left" in prompt.lower()

    def test_contains_mbti(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "ENFP" in prompt

    def test_contains_moral_foundations(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "care" in prompt.lower()
        assert "fairness" in prompt.lower()

    def test_contains_new_values(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "religious" in prompt.lower() or "not religious" in prompt.lower()

    def test_contains_occupation(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "professional" in prompt.lower()

    def test_contains_marital(self):
        prompt = build_prompt(_make_persona(), style="narrative")
        assert "married" in prompt.lower()


class TestBulletPrompt:
    def test_bullet_format(self):
        prompt = build_prompt(_make_persona(), style="bullet")
        assert prompt.startswith("- Age:")
        assert "- Openness:" in prompt

    def test_contains_values(self):
        prompt = build_prompt(_make_persona(), style="bullet")
        assert "0.72" in prompt  # openness
        assert "0.63" in prompt  # risk_aversion

    def test_contains_new_fields(self):
        prompt = build_prompt(_make_persona(), style="bullet")
        assert "- Religiosity:" in prompt
        assert "- Trust in people:" in prompt
        assert "- Environmental priority:" in prompt
        assert "- Gender equality:" in prompt
        assert "- Immigration openness:" in prompt
        assert "- Moral care:" in prompt
        assert "- MBTI:" in prompt
        assert "- Occupation:" in prompt
        assert "- Marital status:" in prompt


class TestMinimalPrompt:
    def test_compact(self):
        prompt = build_prompt(_make_persona(), style="minimal")
        assert "34y" in prompt
        assert "O=0.72" in prompt

    def test_contains_mbti(self):
        prompt = build_prompt(_make_persona(), style="minimal")
        assert "ENFP" in prompt

    def test_contains_moral_foundations(self):
        prompt = build_prompt(_make_persona(), style="minimal")
        assert "MF:" in prompt
        assert "Ca=" in prompt


class TestCustomTemplate:
    def test_custom_template(self):
        template = "Name: {{ age }}y {{ gender }} from {{ country }}"
        prompt = build_prompt(_make_persona(), custom_template=template)
        assert "34y female from Brazil" in prompt


class TestBuildPrompts:
    def test_multiple(self):
        personas = [_make_persona(), _make_persona()]
        prompts = build_prompts(personas)
        assert len(prompts) == 2
        for p in prompts:
            assert "34" in p


def _make_demographics_only_persona() -> Persona:
    return Persona(
        demographics=Demographics(
            age=45,
            gender=Gender.MALE,
            education=Education.SECONDARY,
            income=Income.MIDDLE,
            country="Japan",
            city_type=CityType.URBAN,
            occupation=Occupation.BLUE_COLLAR,
            marital_status=MaritalStatus.MARRIED,
        ),
    )


class TestNoPsychologyPrompt:
    def test_narrative_no_psychology(self):
        prompt = build_prompt(_make_demographics_only_persona(), style="narrative")
        assert "45" in prompt
        assert "male" in prompt
        assert "Japan" in prompt
        assert "Personality:" not in prompt
        assert "Moral foundations:" not in prompt

    def test_bullet_no_psychology(self):
        prompt = build_prompt(_make_demographics_only_persona(), style="bullet")
        assert "Age: 45" in prompt
        assert "Gender: male" in prompt
        assert "MBTI" not in prompt
        assert "Openness" not in prompt

    def test_minimal_no_psychology(self):
        prompt = build_prompt(_make_demographics_only_persona(), style="minimal")
        assert "45y" in prompt
        assert "Big5:" not in prompt
