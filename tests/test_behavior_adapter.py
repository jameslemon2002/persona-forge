"""Tests for behavior adapter."""

from persona_engine.output.behavior_adapter import adapt_behavior, adapt_and_format
from persona_engine.schema import (
    BigFive,
    BehavioralBias,
    CityType,
    Demographics,
    Education,
    Gender,
    Income,
    MBTIType,
    MoralFoundations,
    Persona,
    PoliticalOrientation,
    Values,
)


def _persona_with(risk_aversion=0.5, conformity=0.5, extraversion=0.5,
                  trust_in_authority=0.5, confirmation_bias=0.5,
                  collectivism=0.5, religiosity=0.5, trust_in_people=0.5,
                  agreeableness=0.5, openness=0.5,
                  moral_care=0.5, moral_fairness=0.5,
                  moral_loyalty=0.5, moral_authority=0.5,
                  moral_purity=0.5) -> Persona:
    return Persona(
        demographics=Demographics(
            age=30, gender=Gender.MALE, education=Education.BACHELOR,
            income=Income.MIDDLE, country="US", city_type=CityType.URBAN,
        ),
        personality=BigFive(
            openness=openness, conscientiousness=0.5, extraversion=extraversion,
            agreeableness=agreeableness, neuroticism=0.5,
        ),
        mbti=MBTIType.ENFP,
        values=Values(
            political_orientation=PoliticalOrientation.CENTER,
            risk_aversion=risk_aversion,
            collectivism=collectivism,
            religiosity=religiosity,
            trust_in_people=trust_in_people,
            env_priority=0.5,
            gender_equality=0.5,
            immigration_openness=0.5,
        ),
        moral_foundations=MoralFoundations(
            care=moral_care,
            fairness=moral_fairness,
            loyalty=moral_loyalty,
            authority=moral_authority,
            purity=moral_purity,
        ),
        behavioral_bias=BehavioralBias(
            confirmation_bias=confirmation_bias,
            conformity=conformity,
            trust_in_authority=trust_in_authority,
        ),
    )


class TestDecisionStyle:
    def test_high_risk_aversion(self):
        hints = adapt_behavior(_persona_with(risk_aversion=0.85))
        assert "cautious" in hints.decision_style.lower()

    def test_low_risk_aversion(self):
        hints = adapt_behavior(_persona_with(risk_aversion=0.15))
        assert "bold" in hints.decision_style.lower()


class TestOpinionUpdate:
    def test_high_conformity(self):
        hints = adapt_behavior(_persona_with(conformity=0.80))
        assert "majority" in hints.opinion_update_style.lower()

    def test_low_conformity(self):
        hints = adapt_behavior(_persona_with(conformity=0.20))
        assert "independent" in hints.opinion_update_style.lower()

    def test_high_trust_in_people(self):
        hints = adapt_behavior(_persona_with(trust_in_people=0.85))
        assert "trust" in hints.opinion_update_style.lower() or "benefit" in hints.opinion_update_style.lower()

    def test_low_trust_in_people(self):
        hints = adapt_behavior(_persona_with(trust_in_people=0.15))
        assert "wary" in hints.opinion_update_style.lower() or "verify" in hints.opinion_update_style.lower()


class TestCommunicationStyle:
    def test_high_extraversion(self):
        hints = adapt_behavior(_persona_with(extraversion=0.85))
        assert "talkative" in hints.communication_style.lower()

    def test_low_extraversion(self):
        hints = adapt_behavior(_persona_with(extraversion=0.20))
        assert "reserved" in hints.communication_style.lower()


class TestTrustStyle:
    def test_high_trust(self):
        hints = adapt_behavior(_persona_with(trust_in_authority=0.80))
        assert "trust" in hints.trust_style.lower()

    def test_low_trust(self):
        hints = adapt_behavior(_persona_with(trust_in_authority=0.20))
        assert "skeptical" in hints.trust_style.lower()

    def test_high_religiosity(self):
        hints = adapt_behavior(_persona_with(religiosity=0.85))
        assert "faith" in hints.trust_style.lower() or "religious" in hints.trust_style.lower()


class TestMoralReasoning:
    def test_care_dominant(self):
        hints = adapt_behavior(_persona_with(
            moral_care=0.90, moral_fairness=0.85,
            moral_loyalty=0.20, moral_authority=0.20, moral_purity=0.20,
        ))
        assert "care" in hints.moral_reasoning_style.lower() or "harm" in hints.moral_reasoning_style.lower()

    def test_binding_dominant(self):
        hints = adapt_behavior(_persona_with(
            moral_care=0.20, moral_fairness=0.20,
            moral_loyalty=0.90, moral_authority=0.85, moral_purity=0.80,
        ))
        assert "loyalty" in hints.moral_reasoning_style.lower() or "authority" in hints.moral_reasoning_style.lower()

    def test_moral_reasoning_in_prompt(self):
        result = adapt_and_format(_persona_with())
        assert "Moral reasoning:" in result


class TestBiasNotes:
    def test_high_confirmation_bias(self):
        hints = adapt_behavior(_persona_with(confirmation_bias=0.80))
        assert any("confirm" in note.lower() for note in hints.bias_notes)

    def test_high_collectivism(self):
        hints = adapt_behavior(_persona_with(collectivism=0.85))
        assert any("group" in note.lower() for note in hints.bias_notes)

    def test_low_collectivism(self):
        hints = adapt_behavior(_persona_with(collectivism=0.15))
        assert any("individual" in note.lower() for note in hints.bias_notes)


class TestToPrompt:
    def test_format(self):
        result = adapt_and_format(_persona_with())
        assert isinstance(result, str)
        assert "Decision style:" in result
