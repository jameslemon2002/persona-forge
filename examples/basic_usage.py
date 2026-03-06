"""Basic usage of PersonaForge — generate personas and build prompts."""

from persona_engine import PersonaGenerator, build_prompt, adapt_and_format

gen = PersonaGenerator()

# ── 1. Synthetic population ──────────────────────────────────────────
print("=" * 60)
print("1. Synthetic Population (5 personas, Brazil)")
print("=" * 60)

personas = gen.synthetic(n=5, country="Brazil", seed=42)
for p in personas:
    print(f"\n{p.summary()}")
    print(f"  Big5: O={p.personality.openness:.2f} C={p.personality.conscientiousness:.2f} "
          f"E={p.personality.extraversion:.2f} A={p.personality.agreeableness:.2f} "
          f"N={p.personality.neuroticism:.2f}")
    print(f"  Risk aversion: {p.values.risk_aversion:.2f}")

# ── 2. Archetype persona ────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. Archetype: urban_progressive")
print("=" * 60)

personas = gen.from_archetype("urban_progressive", n=1, seed=42)
p = personas[0]
print(f"\n{p.summary()}")

# Generate prompt
prompt = build_prompt(p, style="narrative")
print(f"\nNarrative prompt:\n{prompt}")

# Behavior hints
behavior = adapt_and_format(p)
print(f"\nBehavior hints:\n{behavior}")

# ── 3. Survey-based persona ──────────────────────────────────────────
print("\n" + "=" * 60)
print("3. Survey-based (3 personas from WVS sample)")
print("=" * 60)

personas = gen.from_survey(n=3, seed=42)
for p in personas:
    print(f"\n{p.summary()}")
    prompt = build_prompt(p, style="minimal")
    print(f"  Prompt: {prompt}")

# ── 4. Export to DataFrame ───────────────────────────────────────────
print("\n" + "=" * 60)
print("4. Export to DataFrame")
print("=" * 60)

gen.synthetic(n=10, seed=42)
df = gen.to_dataframe()
print(f"\nDataFrame shape: {df.shape}")
print(f"Columns: {list(df.columns[:8])}...")
print(df.head(3).to_string(index=False))
