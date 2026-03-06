"""PersonaForge — Structured persona generation for LLM agent social simulations.

Package structure:
  persona_engine/
  ├── schema.py              # Data models (Persona, Demographics, BigFive, etc.)
  ├── datasets.py            # Data file loaders
  ├── generator.py           # Unified PersonaGenerator facade
  │
  ├── generation/            # Four generation modes
  │   ├── _sampling.py       # Shared psychological synthesis pipeline
  │   ├── synthetic.py       # Mode 1: Census-table demographics + synthesized psych
  │   ├── archetype.py       # Mode 2: Hand-authored templates
  │   ├── survey.py          # Mode 3: Real survey responses
  │   └── microdata.py       # Mode 4: Real Census PUMS individual records (US only)
  │
  ├── output/                # Persona → LLM prompt conversion
  │   ├── prompt_builder.py  # System prompt generation (narrative/bullet/minimal)
  │   └── behavior_adapter.py# Behavioral hints for LLM steering
  │
  └── validation.py          # Optional: test persona influence on LLM behavior
"""

from .schema import (
    BigFive,
    BehavioralBias,
    CityType,
    Demographics,
    Education,
    FieldProvenance,
    Gender,
    Income,
    MaritalStatus,
    MBTIType,
    MoralFoundations,
    Occupation,
    Persona,
    big5_to_mbti,
    PoliticalOrientation,
    Values,
)
from .generator import PersonaGenerator
from .generation.microdata import from_microdata, list_microdata_countries
from .output.prompt_builder import build_prompt, build_prompts, build_system_prompt
from .output.behavior_adapter import adapt_behavior, adapt_and_format, BehaviorHints
from .validation import (
    ValidationTask,
    ValidationResult,
    ValidationReport,
    validate_persona,
    validate_population,
    BUILTIN_TASKS,
)
from .datasets import (
    load_hofstede,
    load_ipip_distributions,
    load_wvs_sample,
    load_archetypes,
    load_census_distributions,
    list_archetypes,
    list_census_countries,
)

__version__ = "0.1.0"

__all__ = [
    # Schema
    "Persona",
    "Demographics",
    "BigFive",
    "Values",
    "BehavioralBias",
    "FieldProvenance",
    "Gender",
    "Education",
    "Income",
    "CityType",
    "Occupation",
    "MaritalStatus",
    "PoliticalOrientation",
    "MoralFoundations",
    "MBTIType",
    "big5_to_mbti",
    # Generator
    "PersonaGenerator",
    "from_microdata",
    "list_microdata_countries",
    # Output
    "build_prompt",
    "build_prompts",
    "build_system_prompt",
    "adapt_behavior",
    "adapt_and_format",
    "BehaviorHints",
    # Validation
    "ValidationTask",
    "ValidationResult",
    "ValidationReport",
    "validate_persona",
    "validate_population",
    "BUILTIN_TASKS",
    # Datasets
    "load_hofstede",
    "load_ipip_distributions",
    "load_wvs_sample",
    "load_archetypes",
    "load_census_distributions",
    "list_archetypes",
    "list_census_countries",
]
