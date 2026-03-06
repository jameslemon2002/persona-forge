# /// script
# dependencies = [
#   "pydantic>=2.0",
#   "numpy>=1.24",
#   "pandas>=1.5",
#   "jinja2>=3.1",
#   "anthropic>=0.30",
# ]
# ///
"""Run a survey simulation: generate personas, ask each one a question via LLM, collect responses.

Usage:
    python scripts/simulate.py \
        --question "Should the government ban fossil fuels?" \
        --n 20 --country "United States" \
        --output results.csv

    python scripts/simulate.py \
        --question "Is immigration good for the economy?" \
        --mode archetype --archetype urban_progressive --n 10 \
        --provider openai --model gpt-4o \
        --output results.csv

    python scripts/simulate.py \
        --question "Do you support universal basic income?" \
        --personas personas.json \
        --output results.csv
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from persona_engine import PersonaGenerator, build_system_prompt, Persona


def load_personas_from_file(path: str) -> list[Persona]:
    """Load personas from a previously exported JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Persona.model_validate(d) for d in data]


def make_claude_callable(model: str):
    """Create an LLM callable using the Anthropic SDK."""
    import anthropic
    client = anthropic.Anthropic()

    def call(system_prompt: str, user_message: str) -> str:
        message = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text

    return call


def make_openai_callable(model: str):
    """Create an LLM callable using the OpenAI SDK."""
    import openai
    client = openai.OpenAI()

    def call(system_prompt: str, user_message: str) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content

    return call


def main():
    parser = argparse.ArgumentParser(description="Run a persona-based survey simulation via LLM")
    # Question
    parser.add_argument("--question", type=str, required=True, help="The question to ask each persona")
    # Persona source
    parser.add_argument("--personas", type=str, default=None, help="Load personas from JSON file")
    parser.add_argument("--mode", choices=["synthetic", "archetype", "survey"], default="synthetic")
    parser.add_argument("--n", type=int, default=10, help="Number of personas to generate")
    parser.add_argument("--country", type=str, default=None)
    parser.add_argument("--archetype", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    # LLM
    parser.add_argument("--provider", choices=["claude", "openai"], default="claude")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (default: claude-sonnet-4-20250514 or gpt-4o)")
    parser.add_argument("--style", choices=["narrative", "bullet", "minimal"], default="narrative")
    # Output
    parser.add_argument("--output", type=str, default=None, help="Output CSV file")

    args = parser.parse_args()

    # Load or generate personas
    if args.personas:
        personas = load_personas_from_file(args.personas)
        print(f"Loaded {len(personas)} personas from {args.personas}", file=sys.stderr)
    else:
        gen = PersonaGenerator()
        if args.mode == "archetype":
            if not args.archetype:
                parser.error("--archetype required for archetype mode")
            personas = gen.from_archetype(args.archetype, n=args.n, seed=args.seed)
        elif args.mode == "survey":
            personas = gen.from_survey(n=args.n, seed=args.seed)
        else:
            personas = gen.synthetic(n=args.n, country=args.country, seed=args.seed)
        print(f"Generated {len(personas)} personas", file=sys.stderr)

    # Check API key before making any LLM calls
    if args.provider == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            parser.error("ANTHROPIC_API_KEY environment variable not set. "
                         "Get your key at https://console.anthropic.com/")
        model = args.model or "claude-sonnet-4-20250514"
        llm_call = make_claude_callable(model)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            parser.error("OPENAI_API_KEY environment variable not set. "
                         "Get your key at https://platform.openai.com/api-keys")
        model = args.model or "gpt-4o"
        llm_call = make_openai_callable(model)

    print(f"Using {args.provider} ({model})", file=sys.stderr)
    print(f"Question: {args.question}", file=sys.stderr)
    print(f"Running simulation...", file=sys.stderr)

    # Run simulation
    results = []
    for i, p in enumerate(personas):
        system_prompt = build_system_prompt(p, style=args.style)
        response = llm_call(system_prompt, args.question)
        row = {
            "persona_id": p.persona_id,
            "age": p.demographics.age,
            "gender": p.demographics.gender.value,
            "country": p.demographics.country,
            "education": p.demographics.education.value,
            "occupation": p.demographics.occupation.value,
            "marital_status": p.demographics.marital_status.value,
            "mbti": p.mbti.value if p.mbti else "",
            "political": p.values.political_orientation.value if p.values else "",
            "religiosity": f"{p.values.religiosity:.2f}" if p.values else "",
            "collectivism": f"{p.values.collectivism:.2f}" if p.values else "",
            "risk_aversion": f"{p.values.risk_aversion:.2f}" if p.values else "",
            "moral_care": f"{p.moral_foundations.care:.2f}" if p.moral_foundations else "",
            "moral_loyalty": f"{p.moral_foundations.loyalty:.2f}" if p.moral_foundations else "",
            "response": response,
        }
        results.append(row)
        print(f"  [{i+1}/{len(personas)}] {p.summary()}", file=sys.stderr)

    # Output
    if args.output:
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nWrote {len(results)} results to {args.output}", file=sys.stderr)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
