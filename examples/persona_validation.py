"""Persona validation example — test if persona parameters influence LLM behavior.

This example demonstrates the validation framework.
You need to provide your own LLM callable (e.g., OpenAI API wrapper).
"""

from persona_engine import (
    PersonaGenerator,
    validate_population,
    BUILTIN_TASKS,
    build_prompt,
    adapt_and_format,
)


def mock_llm(system_prompt: str, user_message: str) -> str:
    """Mock LLM that simulates persona-influenced responses.

    In real usage, replace this with an actual LLM API call, e.g.:

        import openai
        client = openai.OpenAI()

        def real_llm(system_prompt, user_message):
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            return response.choices[0].message.content
    """
    # Simple keyword-based mock that responds to risk aversion cues in the prompt
    if "cautious" in system_prompt.lower() or "risk-averse" in system_prompt.lower():
        return (
            "I would choose the safe savings account. "
            "I prefer a certain, stable return over gambling with my money. "
            "The conservative approach gives me peace of mind."
        )
    elif "bold" in system_prompt.lower() or "risk-tolerant" in system_prompt.lower():
        return (
            "I'd bet on the startup! "
            "I'm willing to take the gamble for a chance at 5x return. "
            "Fortune favors the bold and aggressive investor."
        )
    else:
        return (
            "I'd carefully weigh both options. "
            "The safe return is guaranteed, but the startup has potential. "
            "I'd probably split the investment to balance risk and reward."
        )


def main():
    gen = PersonaGenerator()

    # Create personas with varying risk aversion
    print("Generating test population...")
    high_risk_averse = gen.from_archetype("retired_worker", n=5, seed=42)
    low_risk_averse = gen.from_archetype("tech_entrepreneur", n=5, seed=42)
    all_personas = high_risk_averse + low_risk_averse

    print(f"Testing {len(all_personas)} personas on {len(BUILTIN_TASKS)} tasks...")
    print()

    # Run validation
    report = validate_population(
        personas=all_personas,
        tasks=[BUILTIN_TASKS[0]],  # Just the risk decision task
        llm_callable=mock_llm,
    )

    # Show results
    print("Validation Results:")
    print("=" * 70)
    for r in report.results:
        print(f"  {r.persona_summary}")
        print(f"    Risk score: {r.metric_value:.2f}")
        print()

    # Summary statistics
    summary = report.summary()
    for task_name, stats in summary.items():
        print(f"Task: {task_name}")
        print(f"  Mean metric: {stats['mean']:.3f} ± {stats['std']:.3f}")
        print(f"  Range: [{stats['min']:.3f}, {stats['max']:.3f}]")

    # Show as DataFrame
    print("\nAs DataFrame:")
    print(report.to_dataframe().to_string(index=False))


if __name__ == "__main__":
    main()
