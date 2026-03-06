---
name: personaforge
description: >
  Run LLM-based social science experiments with synthetic personas. Generates
  structured populations with demographics, Big Five, MBTI, Moral Foundations,
  values, and behavioral biases, then simulates surveys by asking each persona
  questions via LLM API. Use when the user wants to: create synthetic
  populations, run opinion surveys with AI agents, simulate social experiments,
  compare responses across demographics or personality types, or do
  computational social science research.
license: MIT
compatibility: >
  Requires Python 3.9+ and an LLM API key (ANTHROPIC_API_KEY or OPENAI_API_KEY).
  Install dependencies with: pip install -e /path/to/PersonaForge
metadata:
  author: PersonaForge Team
  version: "0.1.0"
  category: ai-simulation
allowed-tools: Bash(python3:*) Bash(pip:*) Read
---

# PersonaForge — AI Social Science Experiment Skill

Run social science experiments with synthetic personas and LLMs. The user describes what they want to study in natural language; you handle persona generation, LLM calls, and data collection.

## Setup (run once per session)

```bash
pip install -e /path/to/PersonaForge
```

Verify the API key is set:
- Claude: `echo $ANTHROPIC_API_KEY`
- OpenAI: `echo $OPENAI_API_KEY`

## Workflow

### Task 1: Generate Personas Only

When the user wants to create a population without running a simulation.

```bash
# Synthetic population (country-specific Hofstede distributions)
python3 scripts/generate.py --mode synthetic --n 100 --country Japan --output personas.json

# From predefined archetypes
python3 scripts/generate.py --mode archetype --archetype urban_progressive --n 20 --output personas.json

# Export as CSV for analysis
python3 scripts/generate.py --mode synthetic --n 200 --country "United States" --output personas.csv

# Preview system prompts
python3 scripts/generate.py --mode synthetic --n 5 --format prompts --style narrative
```

Available archetypes: `urban_progressive`, `rural_conservative`, `tech_entrepreneur`, `retired_worker`, `young_activist`, `academic_researcher`, `blue_collar_worker`, `immigrant_newcomer`, `stay_at_home_parent`, `military_veteran`, `healthcare_worker`, `religious_leader`

### Task 2: Run a Survey Simulation

When the user wants to ask a question to many personas and collect responses.

```bash
# Basic: generate 50 US personas, ask each via Claude, export CSV
python3 scripts/simulate.py \
    --question "Should the government regulate AI development?" \
    --n 50 --country "United States" \
    --output results.csv

# Cross-cultural comparison
python3 scripts/simulate.py --question "Is democracy the best system?" \
    --n 30 --country Japan --output japan_results.csv
python3 scripts/simulate.py --question "Is democracy the best system?" \
    --n 30 --country Brazil --output brazil_results.csv

# Use archetypes for controlled comparison
python3 scripts/simulate.py --question "Should we ban fossil fuels?" \
    --mode archetype --archetype urban_progressive --n 20 --output progressive.csv
python3 scripts/simulate.py --question "Should we ban fossil fuels?" \
    --mode archetype --archetype rural_conservative --n 20 --output conservative.csv

# Use OpenAI instead of Claude
python3 scripts/simulate.py --question "Your question" \
    --n 20 --provider openai --model gpt-4o --output results.csv

# Use previously generated personas
python3 scripts/simulate.py --question "Your question" \
    --personas personas.json --output results.csv
```

### Task 3: Analyze Results

After simulation, help the user analyze the CSV. The output contains:

| Column | Description |
|---|---|
| persona_id | Unique identifier |
| age, gender, country, education | Demographics |
| mbti | MBTI type |
| political | Political orientation |
| religiosity, collectivism, risk_aversion | Value scores (0-1) |
| moral_care, moral_loyalty | Moral foundation scores (0-1) |
| response | Full LLM response text |

Use Python/pandas to analyze:

```python
import pandas as pd

df = pd.read_csv("results.csv")

# Compare by political orientation
print(df.groupby("political")["response"].apply(lambda x: x.str.len().mean()))

# Compare by MBTI
print(df.groupby("mbti")["response"].count())

# Keyword analysis
df["supports"] = df["response"].str.lower().str.contains("support|agree|yes")
print(df.groupby("political")["supports"].mean())
```

### Task 4: Custom Experiments (Python API)

For more complex scenarios, write Python directly:

```python
from persona_engine import PersonaGenerator, build_system_prompt
import anthropic

client = anthropic.Anthropic()
gen = PersonaGenerator()

# Generate and customize
personas = gen.synthetic(n=100, country="Germany", seed=42)

# Multi-round conversation
for p in personas:
    system = build_system_prompt(p)
    messages = []

    # Round 1: initial opinion
    messages.append({"role": "user", "content": "Do you support universal basic income?"})
    r1 = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=256,
                                 system=system, messages=messages)
    messages.append({"role": "assistant", "content": r1.content[0].text})

    # Round 2: challenge
    messages.append({"role": "user", "content": "But studies show it reduces work motivation. Does that change your view?"})
    r2 = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=256,
                                 system=system, messages=messages)

    print(f"{p.summary()} | Changed mind: {'yes' if 'change' in r2.content[0].text.lower() else 'no'}")
```

## Persona Dimensions

Each generated persona includes:

| Component | Fields |
|---|---|
| Demographics | age, gender, education, income, country, city_type, occupation, marital_status |
| Big Five | openness, conscientiousness, extraversion, agreeableness, neuroticism (0-1) |
| MBTI | 16 types (derived from Big Five or set directly) |
| Values | political_orientation, risk_aversion, collectivism, religiosity, trust_in_people, env_priority, gender_equality, immigration_openness |
| Moral Foundations | care, fairness, loyalty, authority, purity (Haidt MFT, 0-1) |
| Behavioral Bias | confirmation_bias, conformity, trust_in_authority (0-1) |

## Script Reference

| Script | Purpose |
|---|---|
| `scripts/generate.py --help` | Generate personas (JSON/CSV/prompts) |
| `scripts/simulate.py --help` | Run survey simulation (question → personas → LLM → CSV) |

## Tips

- Use `--seed` for reproducible experiments
- Start with `--n 5` to test before scaling up
- Cross-cultural studies: run the same question with different `--country` values
- Archetype comparisons: run with different `--archetype` values
- The `--style minimal` option uses fewer tokens (cheaper for large-scale runs)
