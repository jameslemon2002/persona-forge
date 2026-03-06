"""LLM integration examples — plug PersonaForge into Claude, GPT, or any LLM API.

Shows how to use PersonaForge personas as system prompts for real LLM calls.
"""

from persona_engine import (
    PersonaGenerator,
    build_system_prompt,
    validate_population,
    BUILTIN_TASKS,
)


# ── 1. Claude (Anthropic SDK) ─────────────────────────────────────────

def claude_example():
    """Use PersonaForge with the Anthropic Python SDK."""
    import anthropic

    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
    gen = PersonaGenerator()

    # Generate a persona
    persona = gen.from_archetype("urban_progressive", n=1, seed=42)[0]

    # Build complete system prompt (persona + behavioral hints)
    system_prompt = build_system_prompt(persona, style="narrative")

    # Call Claude
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=system_prompt,
        messages=[
            {"role": "user", "content": "Should the government invest more in renewable energy or fossil fuels?"}
        ],
    )
    print(f"Persona: {persona.summary()} (MBTI: {persona.mbti.value})")
    print(f"Response: {message.content[0].text}\n")


# ── 2. OpenAI (GPT) ───────────────────────────────────────────────────

def openai_example():
    """Use PersonaForge with the OpenAI Python SDK."""
    import openai

    client = openai.OpenAI()  # uses OPENAI_API_KEY env var
    gen = PersonaGenerator()

    persona = gen.from_archetype("rural_conservative", n=1, seed=42)[0]
    system_prompt = build_system_prompt(persona, style="narrative")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Should the government invest more in renewable energy or fossil fuels?"},
        ],
    )
    print(f"Persona: {persona.summary()} (MBTI: {persona.mbti.value})")
    print(f"Response: {response.choices[0].message.content}\n")


# ── 3. Population-level simulation with Claude ─────────────────────────

def population_simulation():
    """Run the same question across multiple personas and compare responses."""
    import anthropic

    client = anthropic.Anthropic()
    gen = PersonaGenerator()

    # Create diverse population
    personas = gen.synthetic(n=10, country="United States", seed=42)

    question = "What is more important: individual freedom or collective welfare?"

    for p in personas:
        system_prompt = build_system_prompt(p)
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=256,
            system=system_prompt,
            messages=[{"role": "user", "content": question}],
        )
        print(f"{p.summary()} | MBTI: {p.mbti.value} | Collectivism: {p.values.collectivism:.2f}")
        print(f"  → {message.content[0].text[:120]}...")
        print()


# ── 4. Validation framework with real LLM ─────────────────────────────

def validation_with_claude():
    """Use the validation framework to test if personas influence Claude's responses."""
    import anthropic

    client = anthropic.Anthropic()

    def claude_callable(system_prompt: str, user_message: str) -> str:
        """Adapter: PersonaForge's llm_callable interface → Anthropic SDK."""
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text

    gen = PersonaGenerator()
    cautious = gen.from_archetype("retired_worker", n=5, seed=42)
    bold = gen.from_archetype("tech_entrepreneur", n=5, seed=42)

    report = validate_population(
        personas=cautious + bold,
        tasks=BUILTIN_TASKS,
        llm_callable=claude_callable,
    )

    print("Validation Summary:")
    for task_name, stats in report.summary().items():
        print(f"  {task_name}: mean={stats['mean']:.3f} std={stats['std']:.3f}")

    print("\nDetailed Results:")
    print(report.to_dataframe().to_string(index=False))


# ── 5. Any LLM — generic callable pattern ─────────────────────────────

def generic_llm_example():
    """PersonaForge works with any LLM that accepts a system prompt.

    Just implement this interface:
        def my_llm(system_prompt: str, user_message: str) -> str
    """
    gen = PersonaGenerator()
    persona = gen.from_archetype("academic_researcher", n=1, seed=42)[0]
    system_prompt = build_system_prompt(persona)

    # Example: local Ollama
    # import requests
    # def ollama_call(system_prompt, user_message):
    #     resp = requests.post("http://localhost:11434/api/chat", json={
    #         "model": "llama3",
    #         "messages": [
    #             {"role": "system", "content": system_prompt},
    #             {"role": "user", "content": user_message},
    #         ],
    #         "stream": False,
    #     })
    #     return resp.json()["message"]["content"]

    print("System prompt preview:")
    print(system_prompt[:500])
    print("...")


if __name__ == "__main__":
    # Run the generic example (no API key needed)
    generic_llm_example()

    # Uncomment to run real API examples:
    # claude_example()
    # openai_example()
    # population_simulation()
    # validation_with_claude()
