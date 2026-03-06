#!/usr/bin/env python3
# /// script
# dependencies = ["ipumspy", "pandas", "numpy"]
# ///
"""Fetch and process IPUMS International census microdata.

Downloads individual-level census records for multiple countries via the
IPUMS International API, then:
  1. Computes conditional probability tables → datasets/census/{country}.json
  2. Caches weighted subsample records → datasets/ipums_cache/{country}.json

Requirements:
  - IPUMS account: https://international.ipums.org/international/
  - API key: set IPUMS_API_KEY environment variable
  - pip install ipumspy pandas numpy

Usage:
    # Fetch via API (requires IPUMS_API_KEY)
    python scripts/fetch_ipums_data.py --fetch

    # Process already-downloaded IPUMS extract files
    python scripts/fetch_ipums_data.py --input path/to/extract.csv.gz --ddi path/to/extract.xml

    # List available samples
    python scripts/fetch_ipums_data.py --list-samples

IPUMS International variable harmonization:
    AGE       → Age (harmonized across countries)
    SEX       → Sex (1=male, 2=female)
    MARST     → Marital status (harmonized: 1-4)
    EDATTAIN  → Educational attainment (harmonized: 1-4)
    OCCISCO   → Occupation, ISCO-based (harmonized)
    INCTOT    → Total income (harmonized, not available for all countries)
    PERWT     → Person weight

Source: IPUMS International, Minnesota Population Center
        https://international.ipums.org/international/
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
CENSUS_DIR = DATASETS_DIR / "census"
CACHE_DIR = DATASETS_DIR / "ipums_cache"
SUBSAMPLE_SIZE = 50_000  # Per country

# ── Country sample mapping ────────────────────────────────────────────
# Format: country_name → (sample_id, iso3, census_year)
# Sample IDs from https://international.ipums.org/international-action/samples/sample_ids
COUNTRY_SAMPLES = {
    "united_kingdom": ("uk2001a", "GBR", 2001),
    "india":          ("in2009a", "IND", 2009),
    "brazil":         ("br2010a", "BRA", 2010),
    "nigeria":        ("ng2010a", "NGA", 2010),
    "south_africa":   ("za2016a", "ZAF", 2016),
    "germany":        ("de1987a", "DEU", 1987),
    "china":          ("cn2000a", "CHN", 2000),
    "mexico":         ("mx2020a", "MEX", 2020),
    "canada":         ("ca2011a", "CAN", 2011),
    "indonesia":      ("id2010a", "IDN", 2010),
}

# IPUMS International harmonized variables we request
IPUMS_VARIABLES = ["AGE", "SEX", "MARST", "EDATTAIN", "OCCISCO", "INCTOT", "PERWT"]

# ── IPUMS variable mappings ───────────────────────────────────────────

# MARST: Marital status (harmonized)
# 1 = Single/never married, 2 = Married/in union, 3 = Separated/divorced/spouse absent
# 4 = Widowed, 9 = Unknown
MARST_MAP = {
    1: "single",
    2: "married",
    3: "divorced",   # includes separated
    4: "widowed",
}

# EDATTAIN: Educational attainment (harmonized)
# 1 = Less than primary completed, 2 = Primary completed
# 3 = Secondary completed, 4 = University completed
EDATTAIN_MAP = {
    0: "no_formal",   # NIU (not in universe)
    1: "no_formal",   # Less than primary
    2: "primary",     # Primary completed
    3: "secondary",   # Secondary completed
    4: "bachelor",    # University completed (includes all tertiary)
}

# OCCISCO: Occupation, ISCO-88 based (harmonized)
# 1 = Legislators/managers, 2 = Professionals, 3 = Technicians
# 4 = Clerks, 5 = Service/sales, 6 = Skilled agricultural
# 7 = Craft/trade, 8 = Plant/machine operators, 9 = Elementary occupations
# 10 = Armed forces, 97 = Response suppressed, 98 = Unknown, 99 = NIU
OCCISCO_MAP = {
    1: "management",
    2: "professional",
    3: "white_collar",     # Technicians → white_collar
    4: "white_collar",     # Clerks → white_collar
    5: "service",          # Service/sales
    6: "blue_collar",      # Skilled agricultural
    7: "blue_collar",      # Craft/trade
    8: "blue_collar",      # Plant/machine operators
    9: "service",          # Elementary occupations → service
    10: "military",        # Armed forces
}

# ── Age groups ────────────────────────────────────────────────────────
AGE_GROUPS = {
    "18-25": (18, 25),
    "26-40": (26, 40),
    "41-60": (41, 60),
    "61+":   (61, 120),
}

# Income quintile thresholds (relative within country, computed from data)
INCOME_LEVELS = ["low", "lower_middle", "middle", "upper_middle", "high"]


def age_group(age: int) -> str | None:
    for name, (lo, hi) in AGE_GROUPS.items():
        if lo <= age <= hi:
            return name
    return None


def normalize_dist(counts: dict) -> dict:
    total = sum(counts.values())
    if total == 0:
        return counts
    return {k: round(v / total, 4) for k, v in counts.items()}


# ── Data processing ───────────────────────────────────────────────────

def process_microdata(df: pd.DataFrame, country: str, sample_id: str, census_year: int) -> dict:
    """Process IPUMS microdata DataFrame into census probability tables.

    Returns dict with:
      - _source metadata
      - marital_by_age
      - income_by_education
      - occupation_by_age
    """
    # Filter to adults 18+
    df = df[df["AGE"] >= 18].copy()

    if "PERWT" not in df.columns:
        df["PERWT"] = 1

    # Ensure numeric types
    for col in ["AGE", "SEX", "MARST", "EDATTAIN", "OCCISCO", "PERWT"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 1. Marital status by age ──────────────────────────────────
    marital_by_age = {}
    for ag_name, (lo, hi) in AGE_GROUPS.items():
        mask = (df["AGE"] >= lo) & (df["AGE"] <= hi) & df["MARST"].isin(MARST_MAP.keys())
        subset = df[mask]
        if subset.empty:
            continue
        counts = defaultdict(float)
        for _, row in subset.iterrows():
            status = MARST_MAP.get(int(row["MARST"]))
            if status:
                counts[status] += row["PERWT"]
        # Add partnered as small share (IPUMS doesn't distinguish cohabitation)
        if "single" in counts and counts["single"] > 0:
            partnered = counts["single"] * 0.04
            counts["partnered"] = partnered
            counts["single"] -= partnered
        else:
            counts["partnered"] = sum(counts.values()) * 0.02
        marital_by_age[ag_name] = normalize_dist(dict(counts))

    # ── 2. Income by education ────────────────────────────────────
    income_by_education = {}
    has_income = "INCTOT" in df.columns and df["INCTOT"].notna().any()

    if has_income:
        # Compute country-specific income quintiles from data
        inc_df = df[df["INCTOT"].notna() & (df["INCTOT"] > 0)].copy()
        inc_df["INCTOT"] = pd.to_numeric(inc_df["INCTOT"], errors="coerce")
        inc_df = inc_df.dropna(subset=["INCTOT"])

        if len(inc_df) > 100:
            quantiles = inc_df["INCTOT"].quantile([0.2, 0.4, 0.6, 0.8]).values
            thresholds = [0] + list(quantiles) + [float("inf")]

            for ed_code, ed_name in EDATTAIN_MAP.items():
                mask = inc_df["EDATTAIN"] == ed_code
                subset = inc_df[mask]
                if len(subset) < 10:
                    continue
                counts = defaultdict(float)
                for _, row in subset.iterrows():
                    inc = row["INCTOT"]
                    for i, level in enumerate(INCOME_LEVELS):
                        if thresholds[i] <= inc < thresholds[i + 1]:
                            counts[level] += row["PERWT"]
                            break
                if ed_name not in income_by_education or sum(counts.values()) > 0:
                    existing = income_by_education.get(ed_name, defaultdict(float))
                    for k, v in counts.items():
                        existing[k] += v
                    income_by_education[ed_name] = dict(existing)

            income_by_education = {k: normalize_dist(v) for k, v in income_by_education.items()}

    if not income_by_education:
        # Fallback: use education level as proxy for income
        income_by_education = _fallback_income_by_education()

    # Ensure all education levels present
    for edu in ["no_formal", "primary", "secondary", "bachelor", "master", "doctorate"]:
        if edu not in income_by_education:
            # Copy from nearest available
            if edu == "master" and "bachelor" in income_by_education:
                base = income_by_education["bachelor"].copy()
                # Shift slightly upward
                base["high"] = round(base.get("high", 0.2) * 1.3, 4)
                base["low"] = round(base.get("low", 0.2) * 0.7, 4)
                income_by_education[edu] = normalize_dist(base)
            elif edu == "doctorate" and "bachelor" in income_by_education:
                base = income_by_education["bachelor"].copy()
                base["high"] = round(base.get("high", 0.2) * 1.5, 4)
                base["low"] = round(base.get("low", 0.2) * 0.5, 4)
                income_by_education[edu] = normalize_dist(base)

    # ── 3. Occupation by age ──────────────────────────────────────
    occupation_by_age = {}
    for ag_name, (lo, hi) in AGE_GROUPS.items():
        mask = (df["AGE"] >= lo) & (df["AGE"] <= hi)
        subset = df[mask]
        if subset.empty:
            continue
        counts = defaultdict(float)
        for _, row in subset.iterrows():
            occ_code = row.get("OCCISCO")
            if pd.notna(occ_code) and int(occ_code) in OCCISCO_MAP:
                occ = OCCISCO_MAP[int(occ_code)]
                counts[occ] += row["PERWT"]
            else:
                # NIU / unknown — infer from age
                if row["AGE"] >= 62:
                    counts["retired"] += row["PERWT"]
                elif row["AGE"] <= 24:
                    counts["student"] += row["PERWT"]
                else:
                    counts["homemaker"] += row["PERWT"]

        # Add student/retired/unemployed if not from OCCISCO
        if ag_name == "18-25" and "student" not in counts:
            total = sum(counts.values())
            counts["student"] = total * 0.3
        if ag_name == "61+" and "retired" not in counts:
            total = sum(counts.values())
            counts["retired"] = total * 0.5

        occupation_by_age[ag_name] = normalize_dist(dict(counts))

    result = {
        "_source": {
            "description": "Conditional probability tables computed from IPUMS International census microdata",
            "sample_id": sample_id,
            "census_year": census_year,
            "provider": "IPUMS International, Minnesota Population Center",
            "url": "https://international.ipums.org/international/",
            "variables": IPUMS_VARIABLES,
            "n_records": len(df),
            "generated_by": "scripts/fetch_ipums_data.py",
        },
        "marital_by_age": marital_by_age,
        "income_by_education": income_by_education,
        "occupation_by_age": occupation_by_age,
    }

    return result


def _fallback_income_by_education() -> dict:
    """Fallback income distribution when INCTOT is not available."""
    return {
        "no_formal":  {"low": 0.50, "lower_middle": 0.25, "middle": 0.15, "upper_middle": 0.07, "high": 0.03},
        "primary":    {"low": 0.40, "lower_middle": 0.28, "middle": 0.18, "upper_middle": 0.10, "high": 0.04},
        "secondary":  {"low": 0.25, "lower_middle": 0.28, "middle": 0.25, "upper_middle": 0.15, "high": 0.07},
        "bachelor":   {"low": 0.10, "lower_middle": 0.15, "middle": 0.25, "upper_middle": 0.28, "high": 0.22},
        "master":     {"low": 0.06, "lower_middle": 0.10, "middle": 0.20, "upper_middle": 0.30, "high": 0.34},
        "doctorate":  {"low": 0.04, "lower_middle": 0.07, "middle": 0.15, "upper_middle": 0.28, "high": 0.46},
    }


def subsample_records(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Weighted subsample of records for microdata cache."""
    if len(df) <= n:
        return df
    weights = df["PERWT"].values.astype(float)
    weights /= weights.sum()
    indices = rng.choice(len(df), size=n, replace=False, p=weights)
    subset = df.iloc[indices].copy()
    # Rescale weights
    total_w = subset["PERWT"].sum()
    scale = len(subset) / total_w
    subset["PERWT"] = (subset["PERWT"] * scale).clip(lower=1).round().astype(int)
    return subset


def save_microdata_cache(df: pd.DataFrame, country: str):
    """Save subsample of individual records for from_microdata() use."""
    CACHE_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    subset = subsample_records(df, SUBSAMPLE_SIZE, rng)

    # Convert to list of dicts with our variable names
    records = []
    for _, row in subset.iterrows():
        rec = {
            "AGE": int(row["AGE"]),
            "SEX": int(row["SEX"]) if pd.notna(row.get("SEX")) else 1,
            "MARST": int(row["MARST"]) if pd.notna(row.get("MARST")) else 1,
            "EDATTAIN": int(row["EDATTAIN"]) if pd.notna(row.get("EDATTAIN")) else 1,
            "OCCISCO": int(row["OCCISCO"]) if pd.notna(row.get("OCCISCO")) else 99,
            "PERWT": int(row["PERWT"]),
        }
        if "INCTOT" in row and pd.notna(row["INCTOT"]):
            rec["INCTOT"] = int(row["INCTOT"])
        records.append(rec)

    cache_path = CACHE_DIR / f"{country}.json"
    with open(cache_path, "w") as f:
        json.dump(records, f)
    size_mb = cache_path.stat().st_size / 1024 / 1024
    print(f"  Saved {len(records)} records to {cache_path.name} ({size_mb:.1f} MB)")


# ── API-based fetching ────────────────────────────────────────────────

def fetch_via_api(countries: list[str] | None = None):
    """Fetch IPUMS International extracts via the ipumspy API."""
    try:
        from ipumspy import IpumsApiClient, MicrodataExtract, readers
    except ImportError:
        print("ERROR: ipumspy not installed. Run: pip install ipumspy")
        sys.exit(1)

    api_key = os.environ.get("IPUMS_API_KEY")
    if not api_key:
        print("ERROR: Set IPUMS_API_KEY environment variable")
        print("  Get your key at: https://account.ipums.org/api_keys")
        sys.exit(1)

    client = IpumsApiClient(api_key)

    if countries is None:
        countries = list(COUNTRY_SAMPLES.keys())

    for country in countries:
        if country not in COUNTRY_SAMPLES:
            print(f"  WARNING: No IPUMS sample configured for {country}, skipping")
            continue

        sample_id, iso3, census_year = COUNTRY_SAMPLES[country]
        print(f"\n{'='*60}")
        print(f"Processing {country} (sample: {sample_id}, year: {census_year})")
        print(f"{'='*60}")

        # Create extract request
        extract = MicrodataExtract(
            collection="ipumsi",
            samples=[sample_id],
            variables=IPUMS_VARIABLES,
            description=f"PersonaForge: {country} census microdata",
            data_format="csv",
        )

        # Submit and wait
        print("  Submitting extract request...")
        client.submit_extract(extract)
        print(f"  Extract #{extract.extract_id} submitted. Waiting for processing...")
        client.wait_for_extract(extract, timeout=600)

        # Download
        print("  Downloading...")
        client.download_extract(extract, CACHE_DIR)

        # Find and read the downloaded file
        csv_path = list(CACHE_DIR.glob(f"*{sample_id}*.csv*"))[0]
        ddi_path = list(CACHE_DIR.glob(f"*{sample_id}*.xml"))[0]
        print(f"  Reading {csv_path.name}...")

        ddi = readers.read_ipums_ddi(ddi_path)
        df = readers.read_microdata(ddi, csv_path)

        _process_and_save(df, country, sample_id, census_year)


def process_local_file(input_path: str, ddi_path: str | None = None, country: str | None = None):
    """Process a pre-downloaded IPUMS extract file."""
    input_file = Path(input_path)

    if ddi_path:
        # Use ipumspy DDI reader
        try:
            from ipumspy import readers
            ddi = readers.read_ipums_ddi(ddi_path)
            df = readers.read_microdata(ddi, input_file)
        except ImportError:
            print("ipumspy not available, reading as plain CSV...")
            df = pd.read_csv(input_file)
    else:
        df = pd.read_csv(input_file)

    # Detect country from SAMPLE column or filename
    if country is None:
        if "SAMPLE" in df.columns:
            # IPUMS SAMPLE values encode country
            sample_val = str(df["SAMPLE"].iloc[0])
            for cname, (sid, _, _) in COUNTRY_SAMPLES.items():
                if sid[:2] in sample_val.lower():
                    country = cname
                    break
        if country is None:
            # Try filename
            fname = input_file.stem.lower()
            for cname in COUNTRY_SAMPLES:
                if cname in fname or COUNTRY_SAMPLES[cname][0] in fname:
                    country = cname
                    break
        if country is None:
            country = "unknown"
            print(f"  WARNING: Could not detect country. Using '{country}'")

    sample_id = COUNTRY_SAMPLES.get(country, ("unknown", "UNK", 2020))[0]
    census_year = COUNTRY_SAMPLES.get(country, ("unknown", "UNK", 2020))[2]

    print(f"Processing {country} ({len(df)} records)...")
    _process_and_save(df, country, sample_id, census_year)


def _process_and_save(df: pd.DataFrame, country: str, sample_id: str, census_year: int):
    """Process DataFrame and save both census tables and microdata cache."""
    # Compute census probability tables
    tables = process_microdata(df, country, sample_id, census_year)

    # Save census tables
    CENSUS_DIR.mkdir(exist_ok=True)
    census_path = CENSUS_DIR / f"{country}.json"
    with open(census_path, "w") as f:
        json.dump(tables, f, indent=2)
    print(f"  Census tables → {census_path.name}")

    # Validate
    for section in ("marital_by_age", "income_by_education", "occupation_by_age"):
        for key, dist in tables[section].items():
            total = sum(dist.values())
            if abs(total - 1.0) > 0.02:
                print(f"  WARNING: {section}/{key} sums to {total:.4f}")

    # Save microdata cache
    save_microdata_cache(df, country)


def list_samples():
    """List available IPUMS International samples."""
    try:
        from ipumspy import IpumsApiClient
        api_key = os.environ.get("IPUMS_API_KEY")
        if api_key:
            client = IpumsApiClient(api_key)
            samples = client.get_all_sample_info("ipumsi")
            print(f"Available IPUMS International samples ({len(samples)}):")
            for s in sorted(samples, key=lambda x: x.get("name", ""))[:50]:
                print(f"  {s.get('name', '?')}: {s.get('description', '')}")
            return
    except (ImportError, Exception) as e:
        print(f"Note: Could not fetch live sample list ({e})")

    print("\nConfigured samples:")
    for country, (sample_id, iso3, year) in sorted(COUNTRY_SAMPLES.items()):
        print(f"  {country:20s}  {sample_id:10s}  {iso3}  {year}")

    print("\nCountries NOT available in IPUMS International:")
    print("  Japan, South Korea, Australia")
    print("  (These use World Bank calibrated tables from build_census_tables.py)")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch/process IPUMS International census microdata"
    )
    parser.add_argument("--fetch", action="store_true",
                        help="Fetch via IPUMS API (requires IPUMS_API_KEY)")
    parser.add_argument("--input", type=str,
                        help="Process pre-downloaded extract file (CSV/CSV.gz)")
    parser.add_argument("--ddi", type=str,
                        help="DDI codebook XML file (for --input)")
    parser.add_argument("--country", type=str,
                        help="Country name (for --input)")
    parser.add_argument("--countries", type=str, nargs="+",
                        help="Specific countries to fetch (for --fetch)")
    parser.add_argument("--list-samples", action="store_true",
                        help="List available IPUMS International samples")

    args = parser.parse_args()

    if args.list_samples:
        list_samples()
    elif args.input:
        process_local_file(args.input, args.ddi, args.country)
    elif args.fetch:
        fetch_via_api(args.countries)
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python scripts/fetch_ipums_data.py --list-samples")
        print("  python scripts/fetch_ipums_data.py --fetch")
        print("  python scripts/fetch_ipums_data.py --fetch --countries brazil mexico")
        print("  python scripts/fetch_ipums_data.py --input extract.csv.gz --ddi extract.xml")


if __name__ == "__main__":
    main()
