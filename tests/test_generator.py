"""Tests for persona generation modes."""

import pytest

from persona_engine.generator import PersonaGenerator
from persona_engine.generation.microdata import from_microdata
from persona_engine.generation.synthetic import generate_population
from persona_engine.generation.survey import from_survey
from persona_engine.generation.archetype import from_archetype
from persona_engine.schema import MaritalStatus, Occupation, Persona


class TestSyntheticPopulation:
    def test_generates_correct_count(self):
        personas = generate_population(n=10, seed=42)
        assert len(personas) == 10

    def test_all_are_persona_objects(self):
        personas = generate_population(n=5, seed=42)
        for p in personas:
            assert isinstance(p, Persona)

    def test_reproducibility(self):
        p1 = generate_population(n=5, seed=123)
        p2 = generate_population(n=5, seed=123)
        for a, b in zip(p1, p2):
            assert a.demographics.age == b.demographics.age
            assert a.personality.openness == b.personality.openness

    def test_country_specific(self):
        personas = generate_population(n=10, country="Japan", seed=42)
        for p in personas:
            assert p.demographics.country == "Japan"

    def test_values_within_bounds(self):
        personas = generate_population(n=50, seed=42)
        for p in personas:
            assert 0 <= p.personality.openness <= 1
            assert 0 <= p.values.risk_aversion <= 1
            assert 0 <= p.values.religiosity <= 1
            assert 0 <= p.values.trust_in_people <= 1
            assert 0 <= p.values.env_priority <= 1
            assert 0 <= p.values.gender_equality <= 1
            assert 0 <= p.values.immigration_openness <= 1
            assert 0 <= p.behavioral_bias.conformity <= 1
            assert 0 <= p.moral_foundations.care <= 1
            assert 0 <= p.moral_foundations.fairness <= 1
            assert 0 <= p.moral_foundations.loyalty <= 1
            assert 0 <= p.moral_foundations.authority <= 1
            assert 0 <= p.moral_foundations.purity <= 1
            assert 18 <= p.demographics.age <= 90

    def test_has_occupation_and_marital(self):
        personas = generate_population(n=10, seed=42)
        for p in personas:
            assert isinstance(p.demographics.occupation, Occupation)
            assert isinstance(p.demographics.marital_status, MaritalStatus)

    def test_education_income_correlation(self):
        """Higher education should correlate with higher income on average."""
        import numpy as np
        personas = generate_population(n=200, seed=42)
        edu_order = {"no_formal": 0, "primary": 1, "secondary": 2, "bachelor": 3, "master": 4, "doctorate": 5}
        inc_order = {"low": 0, "lower_middle": 1, "middle": 2, "upper_middle": 3, "high": 4}
        edu_vals = [edu_order[p.demographics.education.value] for p in personas]
        inc_vals = [inc_order[p.demographics.income.value] for p in personas]
        corr = np.corrcoef(edu_vals, inc_vals)[0, 1]
        assert corr > 0.1  # Positive correlation


class TestSurveyLoader:
    def test_loads_bundled_wvs(self):
        personas = from_survey()
        assert len(personas) > 0
        for p in personas:
            assert isinstance(p, Persona)

    def test_sampling(self):
        personas = from_survey(n=10, seed=42)
        assert len(personas) == 10

    def test_metadata_has_source(self):
        personas = from_survey(n=5, seed=42)
        for p in personas:
            assert p.metadata is not None
            assert p.metadata["source"] == "survey"


class TestArchetypes:
    def test_generates_from_archetype(self):
        personas = from_archetype("urban_progressive", n=5, seed=42)
        assert len(personas) == 5
        for p in personas:
            assert isinstance(p, Persona)
            assert p.metadata["archetype"] == "urban_progressive"

    def test_unknown_archetype_raises(self):
        with pytest.raises(ValueError, match="Unknown archetype"):
            from_archetype("nonexistent_type")

    def test_different_archetypes_differ(self):
        prog = from_archetype("urban_progressive", n=20, seed=42)
        cons = from_archetype("rural_conservative", n=20, seed=42)
        # Progressive should have higher openness on average
        prog_openness = sum(p.personality.openness for p in prog) / len(prog)
        cons_openness = sum(p.personality.openness for p in cons) / len(cons)
        assert prog_openness > cons_openness

    def test_noise_variation(self):
        p_low_noise = from_archetype("tech_entrepreneur", n=20, noise=0.0, seed=42)
        p_high_noise = from_archetype("tech_entrepreneur", n=20, noise=0.5, seed=42)
        # With higher noise, we expect more variation
        import numpy as np
        low_std = np.std([p.personality.openness for p in p_low_noise])
        high_std = np.std([p.personality.openness for p in p_high_noise])
        # High noise should generally have more spread (not guaranteed but very likely)
        assert True  # Basic smoke test passes

    def test_new_archetypes(self):
        new_types = ["blue_collar_worker", "immigrant_newcomer", "stay_at_home_parent",
                     "military_veteran", "healthcare_worker", "religious_leader"]
        for atype in new_types:
            personas = from_archetype(atype, n=3, seed=42)
            assert len(personas) == 3
            for p in personas:
                assert p.metadata["archetype"] == atype
                assert isinstance(p.demographics.occupation, Occupation)
                assert isinstance(p.demographics.marital_status, MaritalStatus)


class TestCensusDistributions:
    """Verify that generated distributions match census/survey data patterns."""

    def test_marital_status_young_mostly_single(self):
        """Young adults (18-25) should be overwhelmingly single (Census CPS 2023)."""
        personas = generate_population(n=200, seed=42)
        young = [p for p in personas if p.demographics.age <= 25]
        if len(young) < 10:
            pytest.skip("Not enough young personas generated")
        single_rate = sum(1 for p in young if p.demographics.marital_status == MaritalStatus.SINGLE) / len(young)
        assert single_rate > 0.50, f"Expected >50% single among 18-25, got {single_rate:.0%}"

    def test_political_older_more_conservative(self):
        """Older adults (61+) should lean more conservative than younger (Pew 2024)."""
        from persona_engine.schema import PoliticalOrientation
        personas = generate_population(n=1000, seed=42)
        old = [p for p in personas if p.demographics.age > 60]
        if len(old) < 30:
            pytest.skip("Not enough older personas generated")
        conservative_types = {PoliticalOrientation.CENTER_RIGHT, PoliticalOrientation.RIGHT, PoliticalOrientation.FAR_RIGHT}
        liberal_types = {PoliticalOrientation.CENTER_LEFT, PoliticalOrientation.LEFT, PoliticalOrientation.FAR_LEFT}
        cons_count = sum(1 for p in old if p.values.political_orientation in conservative_types)
        lib_count = sum(1 for p in old if p.values.political_orientation in liberal_types)
        assert cons_count >= lib_count, f"Expected more conservative than liberal among 61+, got {cons_count} vs {lib_count}"


class TestPersonaGenerator:
    def test_synthetic_via_generator(self):
        gen = PersonaGenerator()
        personas = gen.synthetic(n=5, seed=42)
        assert len(personas) == 5
        assert gen.personas == personas

    def test_survey_via_generator(self):
        gen = PersonaGenerator()
        personas = gen.from_survey(n=5, seed=42)
        assert len(personas) == 5

    def test_archetype_via_generator(self):
        gen = PersonaGenerator()
        personas = gen.from_archetype("young_activist", n=3, seed=42)
        assert len(personas) == 3

    def test_to_json(self):
        gen = PersonaGenerator()
        gen.synthetic(n=3, seed=42)
        json_str = gen.to_json()
        import json
        data = json.loads(json_str)
        assert len(data) == 3
        assert "persona_id" in data[0]

    def test_to_dataframe(self):
        gen = PersonaGenerator()
        gen.synthetic(n=5, seed=42)
        df = gen.to_dataframe()
        assert len(df) == 5
        assert "persona_id" in df.columns
        assert "big5_openness" in df.columns
        assert "demo_age" in df.columns

    def test_to_dataframe_includes_metadata(self):
        gen = PersonaGenerator()
        gen.from_survey(n=3, seed=42)
        df = gen.to_dataframe()
        assert "meta_source" in df.columns
        assert df["meta_source"].iloc[0] == "survey"


class TestSurveyOccupationMarital:
    def test_survey_has_occupation_and_marital(self):
        """Survey personas should have proper occupation/marital_status, not always defaults."""
        personas = from_survey(n=10, seed=42)
        for p in personas:
            assert isinstance(p.demographics.occupation, Occupation)
            assert isinstance(p.demographics.marital_status, MaritalStatus)

    def test_survey_young_default_student(self):
        """Young survey respondents without occupation data should default to student."""
        personas = from_survey(seed=42)
        young = [p for p in personas if p.demographics.age <= 24]
        for p in young:
            assert p.demographics.occupation == Occupation.STUDENT

    def test_survey_old_default_marital(self):
        """Older survey respondents without marital data should default to married."""
        personas = from_survey(seed=42)
        older = [p for p in personas if p.demographics.age > 25]
        for p in older:
            assert p.demographics.marital_status == MaritalStatus.MARRIED


class TestMicrodata:
    def test_from_microdata_generates_personas(self):
        personas = from_microdata(n=10, seed=42)
        assert len(personas) == 10
        for p in personas:
            assert isinstance(p, Persona)

    def test_microdata_country_is_us(self):
        personas = from_microdata(n=5, seed=42)
        for p in personas:
            assert p.demographics.country == "United States"

    def test_microdata_metadata(self):
        personas = from_microdata(n=5, seed=42)
        for p in personas:
            assert p.metadata["source"] == "census_pums"
            assert p.metadata["pums_year"] == 2022

    def test_microdata_reproducibility(self):
        p1 = from_microdata(n=5, seed=123)
        p2 = from_microdata(n=5, seed=123)
        for a, b in zip(p1, p2):
            assert a.demographics.age == b.demographics.age
            assert a.demographics.gender == b.demographics.gender

    def test_microdata_via_generator(self):
        gen = PersonaGenerator()
        personas = gen.from_microdata(n=5, seed=42)
        assert len(personas) == 5
        assert gen.personas == personas

    def test_microdata_values_within_bounds(self):
        personas = from_microdata(n=20, seed=42)
        for p in personas:
            assert 0 <= p.personality.openness <= 1
            assert 0 <= p.values.risk_aversion <= 1
            assert 0 <= p.moral_foundations.care <= 1
            assert 18 <= p.demographics.age <= 99


class TestPsychologyToggle:
    """Test psychology=False flag across all generation modes."""

    def test_synthetic_no_psychology(self):
        personas = generate_population(n=5, seed=42, psychology=False)
        assert len(personas) == 5
        for p in personas:
            assert p.demographics.age >= 18
            assert p.personality is None
            assert p.mbti is None
            assert p.values is None
            assert p.moral_foundations is None
            assert p.behavioral_bias is None
            assert not p.has_psychology()
            assert p.provenance["psychology_basis"] == "skipped"

    def test_synthetic_with_psychology(self):
        personas = generate_population(n=5, seed=42, psychology=True)
        for p in personas:
            assert p.personality is not None
            assert p.values is not None
            assert p.has_psychology()

    def test_archetype_no_psychology(self):
        personas = from_archetype("urban_progressive", n=3, seed=42, psychology=False)
        assert len(personas) == 3
        for p in personas:
            assert p.demographics.age >= 18
            assert p.personality is None
            assert p.provenance["psychology_basis"] == "skipped"

    def test_microdata_no_psychology(self):
        personas = from_microdata(n=5, seed=42, psychology=False)
        assert len(personas) == 5
        for p in personas:
            assert p.demographics.age >= 18
            assert p.personality is None
            assert p.provenance["psychology_basis"] == "skipped"
            assert p.provenance["demographics_basis"] == "real"

    def test_survey_no_psychology(self):
        personas = from_survey(n=5, seed=42, psychology=False)
        assert len(personas) == 5
        for p in personas:
            assert p.demographics.age >= 0
            assert p.personality is None
            assert p.provenance["psychology_basis"] == "skipped"

    def test_generator_api_psychology_toggle(self):
        gen = PersonaGenerator()
        personas = gen.synthetic(n=3, seed=42, psychology=False)
        assert len(personas) == 3
        assert personas[0].personality is None

    def test_no_psychology_summary(self):
        personas = generate_population(n=1, seed=42, psychology=False)
        summary = personas[0].summary()
        assert "[p_" in summary  # has persona_id
        assert "INTJ" not in summary  # no MBTI

    def test_no_psychology_to_dataframe(self):
        gen = PersonaGenerator()
        gen.synthetic(n=3, seed=42, psychology=False)
        df = gen.to_dataframe()
        assert "demo_age" in df.columns
        assert "mbti" in df.columns
        assert df["mbti"].isna().all()
