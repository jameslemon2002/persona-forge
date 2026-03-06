"""Direct microdata sampling from real census individual records.

Supports:
  - US Census ACS PUMS 2022 (built-in, auto-fetched)
  - IPUMS International records for 10+ countries (requires setup, see below)

Provenance:
  Demographics — from real individual census records. Age, gender, education,
                 income, occupation, marital status are all from actual survey
                 respondents, preserving joint distributions.
  Psychology   — fully synthesized via _sampling.py pipeline.

US data: auto-fetched from Census Bureau API on first use.
IPUMS data: run `scripts/fetch_ipums_data.py` first to download and cache.
  Available countries: UK, India, Brazil, Nigeria, South Africa, Germany,
  China, Mexico, Canada, Indonesia.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from urllib.request import urlopen, Request

import numpy as np

from ..datasets import load_ipip_distributions
from ..schema import (
    Demographics,
    Education,
    Gender,
    Income,
    MaritalStatus,
    Occupation,
    Persona,
)
from ._sampling import (
    clamp,
    synthesize_psychology,
    weighted_choice,
)

_DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"
_PUMS_BASE = "https://api.census.gov/data/2022/acs/acs1/pums"
_CACHE_PATH = _DATASETS_DIR / "pums_cache.json"
_IPUMS_CACHE_DIR = _DATASETS_DIR / "ipums_cache"
_SUBSAMPLE_SIZE = 50_000  # Pre-subsample to keep cache file ~5 MB

# Countries with IPUMS International microdata support
_IPUMS_COUNTRY_MAP = {
    "united kingdom": "united_kingdom",
    "uk": "united_kingdom",
    "india": "india",
    "brazil": "brazil",
    "nigeria": "nigeria",
    "south africa": "south_africa",
    "germany": "germany",
    "china": "china",
    "mexico": "mexico",
    "canada": "canada",
    "indonesia": "indonesia",
}

# Country display names for provenance
_COUNTRY_NAMES = {
    "united_states": "United States",
    "united_kingdom": "United Kingdom",
    "india": "India",
    "brazil": "Brazil",
    "nigeria": "Nigeria",
    "south_africa": "South Africa",
    "germany": "Germany",
    "china": "China",
    "mexico": "Mexico",
    "canada": "Canada",
    "indonesia": "Indonesia",
}

# ── PUMS variable mappings ────────────────────────────────────────────

_SEX_MAP = {"1": "male", "2": "female"}

_MAR_MAP = {
    "1": MaritalStatus.MARRIED,
    "2": MaritalStatus.WIDOWED,
    "3": MaritalStatus.DIVORCED,
    "4": MaritalStatus.DIVORCED,   # Separated
    "5": MaritalStatus.SINGLE,
}

_SCHL_MAP = {}
for _i in range(1, 12):
    _SCHL_MAP[str(_i)] = Education.NO_FORMAL
for _i in range(12, 16):
    _SCHL_MAP[str(_i)] = Education.PRIMARY
for _i in range(16, 21):
    _SCHL_MAP[str(_i)] = Education.SECONDARY
_SCHL_MAP["21"] = Education.BACHELOR
_SCHL_MAP["22"] = Education.MASTER
_SCHL_MAP["23"] = Education.MASTER       # Professional degree
_SCHL_MAP["24"] = Education.DOCTORATE

_INCOME_THRESHOLDS = [
    (0, 20000, Income.LOW),
    (20000, 35000, Income.LOWER_MIDDLE),
    (35000, 55000, Income.MIDDLE),
    (55000, 90000, Income.UPPER_MIDDLE),
    (90000, float("inf"), Income.HIGH),
]


def _income_from_pincp(pincp: int) -> Income:
    for lo, hi, level in _INCOME_THRESHOLDS:
        if lo <= pincp < hi:
            return level
    return Income.HIGH


def _occupation_from_soc(socp: str, esr: str, cow: str, age: int, schl: str) -> Occupation:
    """Map Census SOC/ESR/COW codes to Occupation enum (US PUMS format)."""
    if esr in ("4", "5"):
        return Occupation.MILITARY
    if esr == "3":
        return Occupation.UNEMPLOYED
    if esr == "6":
        if age >= 62:
            return Occupation.RETIRED
        if age <= 24 and schl and _SCHL_MAP.get(schl) in (Education.NO_FORMAL, Education.PRIMARY, Education.SECONDARY):
            return Occupation.STUDENT
        return Occupation.HOMEMAKER
    if cow in ("6", "7"):
        return Occupation.SELF_EMPLOYED
    if not socp:
        return Occupation.WHITE_COLLAR
    try:
        soc_major = socp[:2]
    except (TypeError, IndexError):
        return Occupation.WHITE_COLLAR
    if soc_major == "11":
        return Occupation.MANAGEMENT
    if soc_major in ("13", "15", "17", "19", "21", "23", "25", "29"):
        return Occupation.PROFESSIONAL
    if soc_major in ("27", "41", "43"):
        return Occupation.WHITE_COLLAR
    if soc_major in ("31", "33", "35", "37", "39"):
        return Occupation.SERVICE
    if soc_major in ("45", "47", "49", "51", "53"):
        return Occupation.BLUE_COLLAR
    if soc_major == "55":
        return Occupation.MILITARY
    return Occupation.SERVICE


# ── IPUMS International variable mappings ─────────────────────────────

_IPUMS_MARST_MAP = {
    1: MaritalStatus.SINGLE,     # Single/never married
    2: MaritalStatus.MARRIED,    # Married/in union
    3: MaritalStatus.DIVORCED,   # Separated/divorced
    4: MaritalStatus.WIDOWED,    # Widowed
}

_IPUMS_EDATTAIN_MAP = {
    0: Education.NO_FORMAL,   # NIU
    1: Education.NO_FORMAL,   # Less than primary
    2: Education.PRIMARY,     # Primary completed
    3: Education.SECONDARY,   # Secondary completed
    4: Education.BACHELOR,    # University completed (bachelor's)
    5: Education.MASTER,      # Master's degree
    6: Education.DOCTORATE,   # Doctoral degree
}

_IPUMS_OCCISCO_MAP = {
    1: Occupation.MANAGEMENT,     # Legislators/managers
    2: Occupation.PROFESSIONAL,   # Professionals
    3: Occupation.WHITE_COLLAR,   # Technicians
    4: Occupation.WHITE_COLLAR,   # Clerks
    5: Occupation.SERVICE,        # Service/sales
    6: Occupation.BLUE_COLLAR,    # Skilled agricultural
    7: Occupation.BLUE_COLLAR,    # Craft/trade
    8: Occupation.BLUE_COLLAR,    # Plant/machine operators
    9: Occupation.SERVICE,        # Elementary occupations
    10: Occupation.MILITARY,      # Armed forces
}


def _demographics_from_ipums(rec: dict, rng) -> tuple[Demographics, str]:
    """Extract demographics from an IPUMS International record."""
    age = int(rec["AGE"])
    sex_code = int(rec.get("SEX", 1))
    gender_str = "male" if sex_code == 1 else "female"
    gender = Gender.MALE if sex_code == 1 else Gender.FEMALE

    marst = int(rec.get("MARST", 1))
    marital_status = _IPUMS_MARST_MAP.get(marst, MaritalStatus.SINGLE)

    edattain = int(rec.get("EDATTAIN", 1))
    education = _IPUMS_EDATTAIN_MAP.get(edattain, Education.SECONDARY)

    # Use EMPSTAT if available (stored by build_public_microdata.py)
    empstat = rec.get("EMPSTAT", "")
    occisco = int(rec.get("OCCISCO", 99))

    if empstat == "unemployed":
        occupation = Occupation.UNEMPLOYED
    elif empstat == "retired":
        occupation = Occupation.RETIRED
    elif empstat == "student":
        occupation = Occupation.STUDENT
    elif empstat == "homemaker":
        occupation = Occupation.HOMEMAKER
    elif empstat == "self_employed":
        if occisco in _IPUMS_OCCISCO_MAP:
            occupation = _IPUMS_OCCISCO_MAP[occisco]
        else:
            occupation = Occupation.SELF_EMPLOYED
    elif occisco in _IPUMS_OCCISCO_MAP:
        occupation = _IPUMS_OCCISCO_MAP[occisco]
    elif age >= 62:
        occupation = Occupation.RETIRED
    elif age <= 24:
        occupation = Occupation.STUDENT
    else:
        occupation = Occupation.HOMEMAKER

    # Income: use INCTOT if available, otherwise estimate from education
    inctot = rec.get("INCTOT")
    if inctot is not None and int(inctot) > 0:
        income = _income_from_pincp(int(inctot))
    else:
        income = _income_from_education(education)

    return Demographics(
        age=age, gender=gender, education=education, income=income,
        country=rec.get("_country_name", "Unknown"),
        occupation=occupation, marital_status=marital_status,
    ), gender_str


def _income_from_education(education: Education) -> Income:
    """Rough income estimate when INCTOT is not available."""
    _map = {
        Education.NO_FORMAL: Income.LOW,
        Education.PRIMARY: Income.LOWER_MIDDLE,
        Education.SECONDARY: Income.MIDDLE,
        Education.BACHELOR: Income.UPPER_MIDDLE,
        Education.MASTER: Income.UPPER_MIDDLE,
        Education.DOCTORATE: Income.HIGH,
    }
    return _map.get(education, Income.MIDDLE)


# ── PUMS data fetching ───────────────────────────────────────────────

def _fetch_pums_records() -> list[dict]:
    """Fetch PUMS person records from Census API."""
    url = f"{_PUMS_BASE}?get=AGEP,SEX,SCHL,PINCP,MAR,ESR,COW,SOCP,PWGTP&ucgid=0100000US&AGEP=18:99"
    req = Request(url, headers={"User-Agent": "PersonaForge/1.0"})
    resp = urlopen(req, timeout=120)
    data = json.loads(resp.read().decode())
    header = data[0]
    return [dict(zip(header, row)) for row in data[1:]]


def _subsample_records(records: list[dict], n: int, rng: np.random.Generator) -> list[dict]:
    """Weighted subsample of PUMS records to reduce cache size."""
    weights = np.array([int(r["PWGTP"]) for r in records], dtype=float)
    weights /= weights.sum()
    indices = rng.choice(len(records), size=min(n, len(records)), replace=False, p=weights)
    subset = [records[int(i)] for i in indices]
    total_w = sum(int(r["PWGTP"]) for r in subset)
    scale = len(subset) / total_w
    for r in subset:
        r["PWGTP"] = str(max(1, round(int(r["PWGTP"]) * scale)))
    return subset


def _load_or_fetch_pums() -> list[dict]:
    """Load PUMS records from cache or fetch from API.

    On first fetch, subsamples ~50K records (weighted) from the full ~2.7M
    to keep the cache file around 5 MB instead of 300+ MB.
    """
    if _CACHE_PATH.exists():
        with open(_CACHE_PATH) as f:
            return json.load(f)
    records = _fetch_pums_records()
    rng = np.random.default_rng(42)
    records = _subsample_records(records, _SUBSAMPLE_SIZE, rng)
    with open(_CACHE_PATH, "w") as f:
        json.dump(records, f)
    return records


# ── Main function ────────────────────────────────────────────────────

def _load_ipums_cache(country_key: str) -> list[dict]:
    """Load IPUMS International cached records for a country."""
    cache_path = _IPUMS_CACHE_DIR / f"{country_key}.json"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"No IPUMS microdata cache for '{country_key}'. "
            f"Run: python scripts/fetch_ipums_data.py --fetch --countries {country_key}\n"
            f"Or download from https://international.ipums.org/ and run:\n"
            f"  python scripts/fetch_ipums_data.py --input <file> --country {country_key}"
        )
    with open(cache_path) as f:
        return json.load(f)


def list_microdata_countries() -> list[str]:
    """Return list of countries with available microdata cache files."""
    available = ["United States"]  # Always available (auto-fetched)
    if _IPUMS_CACHE_DIR.exists():
        for f in sorted(_IPUMS_CACHE_DIR.glob("*.json")):
            name = _COUNTRY_NAMES.get(f.stem, f.stem.replace("_", " ").title())
            available.append(name)
    return available


def from_microdata(
    n: int = 100,
    seed: Optional[int] = None,
    country: Optional[str] = None,
    psychology: bool = True,
) -> list[Persona]:
    """Generate personas by directly sampling real census microdata records.

    Demographics come from real individual census records, preserving their
    joint distribution (age × gender × education × income × occupation × marital).
    Psychological fields are synthesized from demographic priors.

    Args:
        n: Number of personas to generate.
        seed: Random seed for reproducibility.
        country: Country name. Default "United States" (auto-fetched).
                 Other countries require IPUMS data setup first:
                 run `scripts/fetch_ipums_data.py` to download.
                 Use `list_microdata_countries()` to see what's available.
    """
    rng = np.random.default_rng(seed)
    ipip = load_ipip_distributions()

    # Determine data source
    country_key = None
    if country:
        key = country.strip().lower()
        if key in ("united states", "us", "usa"):
            country_key = None  # Use US PUMS
        else:
            country_key = _IPUMS_COUNTRY_MAP.get(key, key.replace(" ", "_"))

    if country_key is None:
        # ── US PUMS path ──────────────────────────────────────────
        return _from_us_pums(n, rng, ipip, psychology=psychology)
    else:
        # ── IPUMS International path ──────────────────────────────
        return _from_ipums(n, rng, ipip, country_key, psychology=psychology)


def _from_us_pums(n: int, rng: np.random.Generator, ipip: dict, psychology: bool = True) -> list[Persona]:
    """Sample from US Census PUMS records."""
    records = _load_or_fetch_pums()

    weights = np.array([int(r["PWGTP"]) for r in records], dtype=float)
    weights /= weights.sum()
    indices = rng.choice(len(records), size=n, replace=True, p=weights)

    personas = []
    for idx in indices:
        rec = records[idx]

        age = int(rec["AGEP"])
        sex = rec.get("SEX", "1")
        gender_str = _SEX_MAP.get(sex, "other")
        gender = Gender(gender_str) if gender_str in ("male", "female") else Gender.OTHER

        schl = rec.get("SCHL", "")
        education = _SCHL_MAP.get(schl, Education.SECONDARY)

        pincp = rec.get("PINCP", "0")
        try:
            income_val = int(float(pincp)) if pincp else 0
        except (ValueError, TypeError):
            income_val = 0
        if income_val < 0:
            income_val = 0
        income = _income_from_pincp(income_val)

        mar = rec.get("MAR", "5")
        marital_status = _MAR_MAP.get(mar, MaritalStatus.SINGLE)

        esr = rec.get("ESR", "6")
        cow = rec.get("COW", "")
        socp = rec.get("SOCP", "")
        occupation = _occupation_from_soc(socp, esr, cow, age, schl)

        demographics = Demographics(
            age=age, gender=gender, education=education, income=income,
            country="United States",
            occupation=occupation, marital_status=marital_status,
        )

        if psychology:
            psych = synthesize_psychology(rng, ipip, age=age, gender=gender_str)
            personas.append(Persona(
                demographics=demographics,
                **psych,
                metadata={"source": "census_pums", "pums_year": 2022},
                provenance={
                    "demographics_basis": "real",
                    "psychology_basis": "synthesized",
                    "country_scope": "US",
                },
            ))
        else:
            personas.append(Persona(
                demographics=demographics,
                metadata={"source": "census_pums", "pums_year": 2022},
                provenance={
                    "demographics_basis": "real",
                    "psychology_basis": "skipped",
                    "country_scope": "US",
                },
            ))

    return personas


def _from_ipums(n: int, rng: np.random.Generator, ipip: dict, country_key: str, psychology: bool = True) -> list[Persona]:
    """Sample from IPUMS International cached records."""
    records = _load_ipums_cache(country_key)
    country_name = _COUNTRY_NAMES.get(country_key, country_key.replace("_", " ").title())

    # Add country name to each record for demographics extraction
    for rec in records:
        rec["_country_name"] = country_name

    weights = np.array([int(r.get("PERWT", 1)) for r in records], dtype=float)
    weights /= weights.sum()
    indices = rng.choice(len(records), size=n, replace=True, p=weights)

    personas = []
    for idx in indices:
        rec = records[idx]

        demographics, gender_str = _demographics_from_ipums(rec, rng)
        age = demographics.age

        if psychology:
            psych = synthesize_psychology(rng, ipip, age=age, gender=gender_str)
            personas.append(Persona(
                demographics=demographics,
                **psych,
                metadata={"source": "ipums_international", "country": country_name},
                provenance={
                    "demographics_basis": "real",
                    "psychology_basis": "synthesized",
                    "country_scope": country_name,
                },
            ))
        else:
            personas.append(Persona(
                demographics=demographics,
                metadata={"source": "ipums_international", "country": country_name},
                provenance={
                    "demographics_basis": "real",
                    "psychology_basis": "skipped",
                    "country_scope": country_name,
                },
            ))

    return personas
