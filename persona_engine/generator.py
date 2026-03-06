"""Unified persona generation API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .generation.archetype import from_archetype
from .generation.microdata import from_microdata as _from_microdata
from .generation.synthetic import generate_population
from .generation.survey import from_survey
from .schema import Persona


class PersonaGenerator:
    """Unified entry point for all persona generation modes.

    Usage:
        gen = PersonaGenerator()

        # Synthetic population
        personas = gen.synthetic(n=100, country="Brazil")

        # From survey data
        personas = gen.from_survey()

        # From archetype
        personas = gen.from_archetype("urban_progressive", n=10)
    """

    def __init__(self) -> None:
        self._personas: list[Persona] = []

    @property
    def personas(self) -> list[Persona]:
        """Return the most recently generated personas."""
        return self._personas

    def synthetic(
        self,
        n: int = 100,
        country: Optional[str] = None,
        seed: Optional[int] = None,
        psychology: bool = True,
    ) -> list[Persona]:
        """Generate a synthetic population.

        Args:
            n: Number of personas.
            country: Country for Hofstede-based cultural values.
            seed: Random seed.
            psychology: If False, skip psychological field synthesis (demographics only).
        """
        self._personas = generate_population(n=n, country=country, seed=seed, psychology=psychology)
        return self._personas

    def from_survey(
        self,
        path: Optional[str | Path] = None,
        column_mapping: Optional[dict[str, str]] = None,
        n: Optional[int] = None,
        seed: Optional[int] = None,
        psychology: bool = True,
    ) -> list[Persona]:
        """Generate personas from survey data.

        Args:
            path: Path to CSV. None uses bundled WVS sample.
            column_mapping: Custom column name mapping.
            n: Sample size (None = all rows).
            seed: Random seed.
            psychology: If False, skip psychological field synthesis (demographics only).
        """
        self._personas = from_survey(
            path=path, column_mapping=column_mapping, n=n, seed=seed, psychology=psychology
        )
        return self._personas

    def from_archetype(
        self,
        name: str,
        n: int = 1,
        noise: float = 0.1,
        seed: Optional[int] = None,
        custom_archetypes: Optional[dict[str, Any]] = None,
        psychology: bool = True,
    ) -> list[Persona]:
        """Generate personas from a named archetype.

        Args:
            name: Archetype name (e.g., 'urban_progressive').
            n: Number of personas.
            noise: Variation amount (0-1).
            seed: Random seed.
            custom_archetypes: Additional archetype definitions.
            psychology: If False, skip psychological fields (demographics only).
        """
        self._personas = from_archetype(
            name=name, n=n, noise=noise, seed=seed,
            custom_archetypes=custom_archetypes, psychology=psychology,
        )
        return self._personas

    def from_microdata(
        self,
        n: int = 100,
        seed: Optional[int] = None,
        country: Optional[str] = None,
        psychology: bool = True,
    ) -> list[Persona]:
        """Generate personas by sampling real census microdata records.

        Demographics come from real census records (preserving joint distributions).
        Psychological fields are synthesized from demographic priors.

        Args:
            n: Number of personas.
            seed: Random seed.
            country: Country name. Default "United States" (auto-fetched).
                     Other countries require IPUMS data setup:
                     run `scripts/fetch_ipums_data.py` first.
            psychology: If False, skip psychological field synthesis (demographics only).
        """
        self._personas = _from_microdata(n=n, seed=seed, country=country, psychology=psychology)
        return self._personas

    def to_json(self, indent: int = 2) -> str:
        """Export current personas as a JSON string."""
        import json
        return json.dumps(
            [p.model_dump(mode="json") for p in self._personas],
            indent=indent,
            ensure_ascii=False,
        )

    def to_dicts(self) -> list[dict[str, Any]]:
        """Export current personas as a list of dicts."""
        return [p.model_dump(mode="json") for p in self._personas]

    def to_dataframe(self) -> pd.DataFrame:
        """Export current personas as a flat DataFrame."""
        rows = []
        for p in self._personas:
            row: dict[str, Any] = {"persona_id": p.persona_id}
            # Flatten demographics
            for k, v in p.demographics.model_dump().items():
                row[f"demo_{k}"] = v
            # Flatten personality (if present)
            if p.personality:
                for k, v in p.personality.model_dump().items():
                    row[f"big5_{k}"] = v
            # MBTI
            row["mbti"] = p.mbti.value if p.mbti else None
            # Flatten values
            if p.values:
                for k, v in p.values.model_dump().items():
                    row[f"val_{k}"] = v
            # Flatten moral foundations
            if p.moral_foundations:
                for k, v in p.moral_foundations.model_dump().items():
                    row[f"mf_{k}"] = v
            # Flatten behavioral bias
            if p.behavioral_bias:
                for k, v in p.behavioral_bias.model_dump().items():
                    row[f"bias_{k}"] = v
            # Flatten metadata
            if p.metadata:
                for k, v in p.metadata.items():
                    row[f"meta_{k}"] = v
            # Flatten provenance
            if p.provenance:
                for k, v in p.provenance.items():
                    row[f"prov_{k}"] = v
            rows.append(row)
        return pd.DataFrame(rows)
