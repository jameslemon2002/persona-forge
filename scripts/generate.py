# /// script
# dependencies = [
#   "pydantic>=2.0",
#   "numpy>=1.24",
#   "pandas>=1.5",
#   "jinja2>=3.1",
# ]
# ///
"""Generate personas and export to JSON or CSV.

Usage:
    python scripts/generate.py --mode synthetic --n 100 --country Japan --output personas.json
    python scripts/generate.py --mode archetype --archetype urban_progressive --n 20 --output personas.csv
    python scripts/generate.py --mode survey --n 50 --output personas.json
    python scripts/generate.py --mode synthetic --n 10 --format prompts --style narrative
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from persona_engine import PersonaGenerator, build_system_prompt


def main():
    parser = argparse.ArgumentParser(description="Generate personas with PersonaForge")
    parser.add_argument("--mode", choices=["synthetic", "archetype", "survey", "microdata"], default="synthetic",
                        help="Generation mode")
    parser.add_argument("--n", type=int, default=10, help="Number of personas")
    parser.add_argument("--country", type=str, default=None, help="Country for synthetic mode")
    parser.add_argument("--archetype", type=str, default=None, help="Archetype name")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--noise", type=float, default=0.1, help="Noise for archetype mode")
    parser.add_argument("--survey-path", type=str, default=None, help="Custom CSV path for survey mode")
    parser.add_argument("--output", type=str, default=None, help="Output file (.json or .csv)")
    parser.add_argument("--format", choices=["json", "csv", "prompts"], default=None,
                        help="Output format (auto-detected from --output extension if not set)")
    parser.add_argument("--style", choices=["narrative", "bullet", "minimal"], default="narrative",
                        help="Prompt style (for --format prompts)")
    parser.add_argument("--no-psychology", action="store_true",
                        help="Skip psychological field synthesis (demographics only)")

    args = parser.parse_args()
    gen = PersonaGenerator()
    psychology = not args.no_psychology

    # Generate
    if args.mode == "synthetic":
        personas = gen.synthetic(n=args.n, country=args.country, seed=args.seed, psychology=psychology)
    elif args.mode == "archetype":
        if not args.archetype:
            parser.error("--archetype is required for archetype mode")
        personas = gen.from_archetype(args.archetype, n=args.n, noise=args.noise, seed=args.seed, psychology=psychology)
    elif args.mode == "survey":
        personas = gen.from_survey(path=args.survey_path, n=args.n, seed=args.seed, psychology=psychology)
    elif args.mode == "microdata":
        personas = gen.from_microdata(n=args.n, seed=args.seed, country=args.country, psychology=psychology)

    # Determine output format
    fmt = args.format
    if fmt is None and args.output:
        ext = Path(args.output).suffix.lower()
        fmt = {".json": "json", ".csv": "csv"}.get(ext, "json")
    elif fmt is None:
        fmt = "json"

    # Output
    if fmt == "prompts":
        lines = []
        for i, p in enumerate(personas):
            prompt = build_system_prompt(p, style=args.style)
            mbti_str = f" (MBTI: {p.mbti.value})" if p.mbti else ""
            lines.append(f"=== Persona {i+1}: {p.summary()}{mbti_str} ===")
            lines.append(prompt)
            lines.append("")
        output_text = "\n".join(lines)
    elif fmt == "csv":
        df = gen.to_dataframe()
        output_text = df.to_csv(index=False)
    else:
        output_text = gen.to_json(indent=2)

    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
        print(f"Wrote {len(personas)} personas to {args.output}", file=sys.stderr)
    else:
        print(output_text)


if __name__ == "__main__":
    main()
