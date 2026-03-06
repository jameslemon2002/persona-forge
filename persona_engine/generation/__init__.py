"""Persona generation modes.

Each mode differs in how *demographics* are sourced, but shares
the same psychological synthesis pipeline (_sampling.py).
"""

from .synthetic import generate_population
from .archetype import from_archetype
from .survey import from_survey
from .microdata import from_microdata

__all__ = [
    "generate_population",
    "from_archetype",
    "from_survey",
    "from_microdata",
]
