#!/usr/bin/env python3
"""Build microdata cache files from publicly downloadable census data.

Downloads and processes individual-level census records from countries that
provide free, no-registration-required microdata:

  - UK: ONS Census 2021 Public Microdata Teaching Sample (604K records)
        https://www.ons.gov.uk/census/aboutcensus/censusproducts/microdatasamples
  - Canada: Statistics Canada 2021 Census PUMF (980K records)
        https://www150.statcan.gc.ca/n1/pub/98m0001x/index-eng.htm

Output: datasets/ipums_cache/{country}.json — harmonized to IPUMS variable format
        (AGE, SEX, MARST, EDATTAIN, OCCISCO, INCTOT, PERWT)
        so they work with persona_engine/generation/microdata.py without changes.

Usage:
    python scripts/build_public_microdata.py              # all countries
    python scripts/build_public_microdata.py --country uk  # just UK
    python scripts/build_public_microdata.py --country canada
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import urlopen, Request

import numpy as np

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
CACHE_DIR = DATASETS_DIR / "ipums_cache"
SUBSAMPLE_SIZE = 50_000


# ══════════════════════════════════════════════════════════════════════
# UK ONS Census 2021 — Public Microdata Teaching Sample
# Source: ONS, Open Government Licence
# https://www.ons.gov.uk/peoplepopulationandcommunity/populationandmigration/
#   populationestimates/datasets/publicmicrodatateachingsampleenglandandwalescensus2021
# ══════════════════════════════════════════════════════════════════════

_UK_URL = (
    "https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/"
    "populationandmigration/populationestimates/datasets/"
    "publicmicrodatateachingsampleenglandandwalescensus2021/"
    "current/upload-publicmicrodatateachingsample.csv"
)

# resident_age_7d: ONS banded age groups
# 1=0-4, 2=5-15, 3=16-24, 4=25-34, 5=35-49, 6=50-64, 7=65+
_UK_AGE_MAP = {
    "1": (2, 2),      # 0-4 → midpoint 2 (will be filtered as <18)
    "2": (10, 10),     # 5-15 → midpoint 10 (will be filtered as <18)
    "3": (20, 20),     # 16-24 → midpoint 20
    "4": (30, 30),     # 25-34 → midpoint 30
    "5": (42, 42),     # 35-49 → midpoint 42
    "6": (57, 57),     # 50-64 → midpoint 57
    "7": (72, 72),     # 65+ → midpoint 72
}

# sex: 1=Female, 2=Male (confirmed by 51.1%/48.9% split matching UK census)
_UK_SEX_MAP = {"1": 2, "2": 1}  # Remap to IPUMS convention: 1=male, 2=female

# legal_partnership_status_6a:
# 1=Never married, 2=Married, 3=In civil partnership,
# 4=Separated, 5=Divorced/dissolved, -8=N/A (under 16)
_UK_MARST_MAP = {
    "1": 1,   # Never married → IPUMS single
    "2": 2,   # Married → IPUMS married
    "3": 2,   # Civil partnership → IPUMS married
    "4": 3,   # Separated → IPUMS divorced/separated
    "5": 3,   # Divorced → IPUMS divorced
}

# economic_activity_status_10m → used to determine occupation
# 1=Employee FT, 2=Employee PT, 3=Self-employed, 4=Unemployed,
# 5=Retired, 6=Student, 7=Looking after home/family,
# 8=Long-term sick/disabled, 9=Other, -8=N/A
_UK_ECON_MAP = {
    "1": "employed",
    "2": "employed",
    "3": "self_employed",
    "4": "unemployed",
    "5": "retired",
    "6": "student",
    "7": "homemaker",
    "8": "inactive",
    "9": "other",
}

# occupation_10a: SOC2020 major groups
# 1=Managers/directors, 2=Professional, 3=Associate professional/technical,
# 4=Administrative/secretarial, 5=Skilled trades, 6=Caring/leisure/other service,
# 7=Sales/customer service, 8=Process/plant/machine operatives, 9=Elementary
_UK_OCC_MAP = {
    "1": 1,   # Managers → OCCISCO management
    "2": 2,   # Professional → OCCISCO professional
    "3": 3,   # Associate professional → OCCISCO technicians (white_collar)
    "4": 4,   # Administrative → OCCISCO clerks (white_collar)
    "5": 7,   # Skilled trades → OCCISCO craft (blue_collar)
    "6": 5,   # Caring/service → OCCISCO service
    "7": 5,   # Sales → OCCISCO service
    "8": 8,   # Machine operatives → OCCISCO operators (blue_collar)
    "9": 9,   # Elementary → OCCISCO elementary (service)
}

# approx_social_grade: 1=AB (higher/intermediate), 2=C1 (supervisory),
# 3=C2 (skilled manual), 4=DE (semi-skilled/unskilled)
# Used for rough income estimation since UK census has no income variable
_UK_INCOME_FROM_GRADE = {
    "1": 4,   # AB → upper_middle/high → INCTOT ~60000
    "2": 3,   # C1 → middle → INCTOT ~35000
    "3": 2,   # C2 → lower_middle → INCTOT ~25000
    "4": 1,   # DE → low → INCTOT ~15000
}

# approx_social_grade → rough annual income proxy (GBP)
_UK_INCOME_PROXY = {
    "1": 55000,
    "2": 35000,
    "3": 25000,
    "4": 15000,
}

# education proxy from occupation/social grade
# ONS teaching sample doesn't have a direct education variable, but
# the full name is "highest_level_of_qualification" — not in teaching sample.
# We infer from social grade: AB→bachelor+, C1→secondary/bachelor,
# C2→secondary, DE→primary/no_formal
_UK_EDATTAIN_FROM_GRADE = {
    "1": 4,   # AB → university
    "2": 3,   # C1 → secondary
    "3": 3,   # C2 → secondary
    "4": 2,   # DE → primary
}


def _download_file(url: str, dest: Path, desc: str) -> Path:
    """Download a file with progress indication."""
    print(f"  Downloading {desc}...")
    req = Request(url, headers={"User-Agent": "PersonaForge/1.0"})
    resp = urlopen(req, timeout=120)
    data = resp.read()
    dest.write_bytes(data)
    size_mb = len(data) / 1024 / 1024
    print(f"  Downloaded {size_mb:.1f} MB")
    return dest


def process_uk(csv_path: Optional[Path] = None) -> list[dict]:
    """Process UK ONS Census 2021 teaching sample into IPUMS-format records."""
    if csv_path is None:
        csv_path = Path(tempfile.mktemp(suffix=".csv"))
        _download_file(_UK_URL, csv_path, "UK ONS Census 2021 teaching sample")

    print(f"  Reading {csv_path}...")
    records = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            age_code = row.get("resident_age_7d", "")
            if age_code not in _UK_AGE_MAP:
                continue
            age = _UK_AGE_MAP[age_code][0]
            if age < 18:
                continue  # Skip children

            sex_code = row.get("sex", "1")
            sex = _UK_SEX_MAP.get(sex_code, 1)

            marst_code = row.get("legal_partnership_status_6a", "-8")
            marst = _UK_MARST_MAP.get(marst_code, 1)  # default single

            grade = row.get("approx_social_grade", "-8")
            edattain = _UK_EDATTAIN_FROM_GRADE.get(grade, 3)  # default secondary

            # Occupation: use economic activity + SOC
            econ_code = row.get("economic_activity_status_10m", "-8")
            econ = _UK_ECON_MAP.get(econ_code, "other")
            occ_code = row.get("occupation_10a", "-8")

            if econ == "retired":
                occisco = 99  # Will map to retired in microdata.py
            elif econ == "student":
                occisco = 99  # Will map to student
            elif econ == "unemployed":
                occisco = 99  # Will map based on age
            elif econ == "homemaker":
                occisco = 99
            elif econ == "self_employed":
                occisco = _UK_OCC_MAP.get(occ_code, 99)
            elif occ_code in _UK_OCC_MAP:
                occisco = _UK_OCC_MAP[occ_code]
            else:
                occisco = 99

            # Income proxy from social grade
            income = _UK_INCOME_PROXY.get(grade, 25000) if grade != "-8" else 25000

            rec = {
                "AGE": age,
                "SEX": sex,
                "MARST": marst,
                "EDATTAIN": edattain,
                "OCCISCO": occisco,
                "INCTOT": income,
                "PERWT": 1,  # Teaching sample is unweighted (1% sample)
                "EMPSTAT": econ,  # Employment status for occupation mapping
            }
            records.append(rec)

    print(f"  Parsed {len(records)} adult records from UK data")
    return records


# ══════════════════════════════════════════════════════════════════════
# Canada Statistics Canada — 2021 Census PUMF Individuals File
# Source: Statistics Canada Open Licence
# https://www150.statcan.gc.ca/n1/pub/98m0001x/index-eng.htm
# ══════════════════════════════════════════════════════════════════════

_CANADA_URL = (
    "https://www150.statcan.gc.ca/n1/pub/98m0001x/2023001/"
    "cen21_ind_98m0001x_part_rec21.zip"
)

# StatCan PUMF 2021 variable mappings
# Column names: AGEGRP, Gender, MarStH, HDGREE, NOC21, LFACT, TotInc, WEIGHT

# AGEGRP: Age groups
# 1=0-4, 2=5-6, 3=7-9, 4=10-11, 5=12-14, 6=15-17, 7=18-19, 8=20-24,
# 9=25-29, 10=30-34, 11=35-39, 12=40-44, 13=45-49, 14=50-54,
# 15=55-59, 16=60-64, 17=65-69, 18=70-74, 19=75-79, 20=80-84, 21=85+
_CA_AGE_MAP = {
    "7": 19, "8": 22, "9": 27, "10": 32, "11": 37, "12": 42,
    "13": 47, "14": 52, "15": 57, "16": 62, "17": 67, "18": 72,
    "19": 77, "20": 82, "21": 88,
}

# Gender: 1=Man+, 2=Woman+
_CA_SEX_MAP = {"1": 1, "2": 2}

# MarStH: Marital status
# 1=Married, 2=Common-law, 3=Never married (single),
# 4=Separated, 5=Divorced, 6=Widowed, 8=Not applicable
_CA_MARST_MAP = {
    "1": 2,   # Married → IPUMS married
    "2": 2,   # Common-law → IPUMS married
    "3": 1,   # Never married → IPUMS single
    "4": 3,   # Separated → IPUMS divorced
    "5": 3,   # Divorced → IPUMS divorced
    "6": 4,   # Widowed → IPUMS widowed
}

# HDGREE: Highest certificate, diploma or degree (2021 PUMF codes)
# 1=None, 2=High school, 3=Trades certificate, 4=Trades diploma,
# 5=Apprenticeship, 6=College diploma <2yr, 7=College diploma 2yr+,
# 8=University below bachelor, 9=Bachelor's, 10=University above bachelor,
# 11=Degree in medicine/dentistry/veterinary/optometry,
# 12=Master's, 13=PhD, 88=N/A, 99=N/A (under 15)
_CA_EDATTAIN_MAP = {
    "1": 1,    # No certificate → less than primary
    "2": 3,    # High school → secondary
    "3": 3,    # Trades cert → secondary
    "4": 3,    # Trades diploma → secondary
    "5": 3,    # Apprenticeship → secondary
    "6": 3,    # College < 2yr → secondary
    "7": 3,    # College 2yr+ → secondary
    "8": 3,    # University below bachelor → secondary
    "9": 4,    # Bachelor's → bachelor
    "10": 5,   # Above bachelor → master
    "11": 5,   # Professional degree (medicine/dentistry) → master
    "12": 5,   # Master's → master
    "13": 6,   # PhD → doctorate
}

# NOC21: National Occupational Classification 2021 (2-digit codes)
# Broad categories by first digit: 0=Legislative/management,
# 1=Business/finance, 2=Sciences/engineering, 3=Health,
# 4=Education/law/social, 5=Art/culture, 6=Sales/service,
# 7=Trades/transport, 8=Natural resources, 9=Manufacturing
_CA_NOC_FIRST_DIGIT_MAP = {
    "0": 1,   # Management → OCCISCO management
    "1": 4,   # Business → OCCISCO clerks (white_collar)
    "2": 2,   # Sciences → OCCISCO professional
    "3": 2,   # Health → OCCISCO professional
    "4": 2,   # Education/law → OCCISCO professional
    "5": 3,   # Art/culture → OCCISCO technicians
    "6": 5,   # Sales/service → OCCISCO service
    "7": 7,   # Trades → OCCISCO craft (blue_collar)
    "8": 6,   # Agriculture → OCCISCO skilled agricultural (blue_collar)
    "9": 8,   # Manufacturing → OCCISCO operators (blue_collar)
}

# LFACT: Labour force activity
# 1=Employed (at work), 2=Employed (absent), 3-8=Unemployed (various),
# 9-10=Not in LF (last worked), 11=Never worked,
# 12=Not in LF (caring for children), 13=Not in LF (retired),
# 14=Not in LF (other), 99=N/A (under 15)
_CA_LF_MAP = {
    "1": "employed", "2": "employed",
    "3": "unemployed", "4": "unemployed", "5": "unemployed",
    "6": "unemployed", "7": "unemployed", "8": "unemployed",
    "9": "not_in_lf", "10": "not_in_lf", "11": "not_in_lf",
    "12": "homemaker", "13": "retired", "14": "not_in_lf",
}


def process_canada(zip_path: Optional[Path] = None) -> list[dict]:
    """Process Canada StatCan 2021 Census PUMF into IPUMS-format records."""
    if zip_path is None:
        zip_path = Path(tempfile.mktemp(suffix=".zip"))
        _download_file(_CANADA_URL, zip_path, "Canada StatCan 2021 Census PUMF")

    print(f"  Extracting {zip_path}...")

    # Find the CSV inside the zip
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv") or n.endswith(".CSV")]
        if not csv_names:
            print(f"  ERROR: No CSV found in zip. Contents: {zf.namelist()[:10]}")
            return []

        csv_name = max(csv_names, key=lambda n: zf.getinfo(n).file_size)
        print(f"  Reading {csv_name} (this may take a moment for ~600MB)...")

        with zf.open(csv_name) as csvfile:
            text = csvfile.read().decode("utf-8", errors="replace")

    lines = text.strip().split("\n")
    reader = csv.DictReader(lines)
    print(f"  Total rows: {len(lines) - 1}")

    records = []
    for row in reader:
        # Age — skip children
        age_code = row.get("AGEGRP", "")
        if age_code not in _CA_AGE_MAP:
            continue
        age = _CA_AGE_MAP[age_code]

        # Sex
        sex_code = row.get("Gender", "1")
        sex = _CA_SEX_MAP.get(sex_code, 1)

        # Marital status
        marst_code = row.get("MarStH", "8")
        marst = _CA_MARST_MAP.get(marst_code, 1)

        # Education
        edu_code = row.get("HDGREE", "99")
        edattain = _CA_EDATTAIN_MAP.get(edu_code, 3)  # default secondary

        # Labour force status
        lf_code = row.get("LFACT", "99")
        lf_status = _CA_LF_MAP.get(lf_code, "not_in_lf")

        # Occupation — use NOC21 first digit for broad category
        noc_code = row.get("NOC21", "99")
        if lf_status == "unemployed":
            occisco = 99
        elif lf_status == "retired":
            occisco = 99
        elif lf_status == "homemaker":
            occisco = 99
        elif noc_code != "99" and len(noc_code) >= 1:
            first_digit = noc_code[0] if noc_code[0].isdigit() else ""
            occisco = _CA_NOC_FIRST_DIGIT_MAP.get(first_digit, 99)
        else:
            occisco = 99

        # Income — TotInc is in CAD, 99999999 = N/A
        income_str = row.get("TotInc", "0")
        try:
            income = int(float(income_str))
            if income >= 99999999 or income < 0:
                income = 0
        except (ValueError, TypeError):
            income = 0

        # Weight
        weight_str = row.get("WEIGHT", "1")
        try:
            weight = max(1, int(float(weight_str)))
        except (ValueError, TypeError):
            weight = 1

        rec = {
            "AGE": age,
            "SEX": sex,
            "MARST": marst,
            "EDATTAIN": edattain,
            "OCCISCO": occisco,
            "INCTOT": income,
            "PERWT": weight,
            "EMPSTAT": lf_status,
        }
        records.append(rec)

    print(f"  Parsed {len(records)} adult records from Canada data")
    return records


# ══════════════════════════════════════════════════════════════════════
# Common: subsample and save cache
# ══════════════════════════════════════════════════════════════════════

def subsample_and_save(records: list[dict], country_key: str, source_info: dict):
    """Subsample records and save to ipums_cache/{country}.json."""
    CACHE_DIR.mkdir(exist_ok=True)

    rng = np.random.default_rng(42)
    n = len(records)

    if n > SUBSAMPLE_SIZE:
        weights = np.array([r["PERWT"] for r in records], dtype=float)
        weights /= weights.sum()
        indices = rng.choice(n, size=SUBSAMPLE_SIZE, replace=False, p=weights)
        subset = [records[int(i)] for i in indices]
        # Rescale weights
        total_w = sum(r["PERWT"] for r in subset)
        scale = len(subset) / total_w
        for r in subset:
            r["PERWT"] = max(1, round(r["PERWT"] * scale))
    else:
        subset = records

    # Remove internal fields (prefixed with _) but keep EMPSTAT
    clean = []
    for r in subset:
        clean.append({k: v for k, v in r.items() if not k.startswith("_")})

    cache_path = CACHE_DIR / f"{country_key}.json"
    with open(cache_path, "w") as f:
        json.dump(clean, f)

    size_mb = cache_path.stat().st_size / 1024 / 1024
    print(f"  Saved {len(clean)} records to {cache_path} ({size_mb:.1f} MB)")


def build_uk(csv_path: Optional[Path] = None):
    """Build UK microdata cache."""
    print("\n" + "=" * 60)
    print("UK: ONS Census 2021 Public Microdata Teaching Sample")
    print("=" * 60)

    records = process_uk(csv_path)
    if not records:
        print("  ERROR: No records processed")
        return

    subsample_and_save(records, "united_kingdom", {
        "source": "ONS Census 2021 Public Microdata Teaching Sample",
        "url": "https://www.ons.gov.uk/census/aboutcensus/censusproducts/microdatasamples",
        "licence": "Open Government Licence v3.0",
        "n_original": len(records),
        "census_year": 2021,
    })


def build_canada(zip_path: Optional[Path] = None):
    """Build Canada microdata cache."""
    print("\n" + "=" * 60)
    print("Canada: Statistics Canada 2021 Census PUMF")
    print("=" * 60)

    records = process_canada(zip_path)
    if not records:
        print("  ERROR: No records processed")
        return

    subsample_and_save(records, "canada", {
        "source": "Statistics Canada 2021 Census PUMF Individuals File",
        "url": "https://www150.statcan.gc.ca/n1/pub/98m0001x/index-eng.htm",
        "licence": "Statistics Canada Open Licence",
        "n_original": len(records),
        "census_year": 2021,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Build microdata cache from publicly available census data"
    )
    parser.add_argument("--country", type=str, choices=["uk", "canada", "all"],
                        default="all", help="Which country to process")
    parser.add_argument("--uk-csv", type=str,
                        help="Path to pre-downloaded UK ONS CSV")
    parser.add_argument("--canada-zip", type=str,
                        help="Path to pre-downloaded Canada PUMF zip")
    args = parser.parse_args()

    if args.country in ("uk", "all"):
        csv_path = Path(args.uk_csv) if args.uk_csv else None
        build_uk(csv_path)

    if args.country in ("canada", "all"):
        zip_path = Path(args.canada_zip) if args.canada_zip else None
        build_canada(zip_path)

    print("\nDone! Microdata cache files are in datasets/ipums_cache/")
    print("You can now use: gen.from_microdata(country='UK')")


if __name__ == "__main__":
    main()
