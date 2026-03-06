"""Utilities for loading bundled and custom datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

_DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
_CENSUS_DIR = _DATASETS_DIR / "census"


def _resolve_path(filename: str, custom_path: Optional[str | Path] = None) -> Path:
    path = Path(custom_path) if custom_path else _DATASETS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return path


def load_hofstede(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load Hofstede cultural dimensions data.

    Returns a DataFrame with columns: country, power_distance, individualism,
    masculinity, uncertainty_avoidance, long_term_orientation, indulgence.
    """
    return pd.read_csv(_resolve_path("hofstede_sample.csv", path))


def load_ipip_distributions(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load Big Five personality trait population distributions.

    Returns a dict with keys: global, by_gender, by_age_group, correlations.
    """
    with open(_resolve_path("ipip_distributions.json", path)) as f:
        return json.load(f)


def load_wvs_sample(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load World Values Survey sample data.

    Returns a DataFrame with respondent-level survey data.
    """
    return pd.read_csv(_resolve_path("wvs_sample.csv", path))


def load_census_distributions(
    country: Optional[str] = None,
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Load census-derived conditional probability tables for a country.

    Each country file has keys: marital_by_age, income_by_education, occupation_by_age.
    Falls back to US data if the requested country is not available.

    Available countries: United States, United Kingdom, Japan, India,
    Brazil, Nigeria, South Africa, Germany, China, Mexico, South Korea,
    Australia, Canada, Indonesia.
    """
    if path:
        with open(_resolve_path("", path)) as f:
            return json.load(f)

    filename = _country_to_census_filename(country)
    census_path = _CENSUS_DIR / filename
    if not census_path.exists():
        # Fall back to US data if country-specific file not yet available
        census_path = _CENSUS_DIR / "united_states.json"
    with open(census_path) as f:
        return json.load(f)


# Country name → census JSON filename in datasets/census/
_COUNTRY_CENSUS_FILES: dict[str, str] = {
    "united states": "united_states.json",
    "us": "united_states.json",
    "usa": "united_states.json",
    "united kingdom": "united_kingdom.json",
    "uk": "united_kingdom.json",
    "britain": "united_kingdom.json",
    "japan": "japan.json",
    "india": "india.json",
    "brazil": "brazil.json",
    "nigeria": "nigeria.json",
    "south africa": "south_africa.json",
    "germany": "germany.json",
    "china": "china.json",
    "mexico": "mexico.json",
    "south korea": "south_korea.json",
    "korea": "south_korea.json",
    "australia": "australia.json",
    "canada": "canada.json",
    "indonesia": "indonesia.json",
}


def _country_to_census_filename(country: Optional[str]) -> str:
    """Map country name to census data filename, falling back to US."""
    if not country:
        return "united_states.json"
    key = country.strip().lower()
    return _COUNTRY_CENSUS_FILES.get(key, "united_states.json")


def list_census_countries() -> list[str]:
    """Return list of countries with available census data files."""
    available = []
    seen_files = set()
    for name, filename in sorted(_COUNTRY_CENSUS_FILES.items()):
        if filename in seen_files:
            continue
        path = _CENSUS_DIR / filename
        if path.exists():
            canonical = max(
                (k for k, v in _COUNTRY_CENSUS_FILES.items() if v == filename),
                key=len,
            )
            if canonical not in available:
                available.append(canonical.title())
            seen_files.add(filename)
    return available


def load_archetypes(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load predefined persona archetype definitions.

    Returns a dict mapping archetype names to their parameter ranges.
    """
    with open(_resolve_path("archetypes.json", path)) as f:
        data = json.load(f)
    return data["archetypes"]


def list_archetypes(path: Optional[str | Path] = None) -> list[str]:
    """Return a list of available archetype names."""
    return list(load_archetypes(path).keys())


def get_hofstede_for_country(
    country: str, path: Optional[str | Path] = None
) -> Optional[dict[str, float]]:
    """Get Hofstede dimensions for a specific country.

    Returns None if country not found.
    """
    df = load_hofstede(path)
    row = df[df["country"].str.lower() == country.lower()]
    if row.empty:
        return None
    record = row.iloc[0].to_dict()
    record.pop("country", None)
    return {k: float(v) if pd.notna(v) else None for k, v in record.items()}
