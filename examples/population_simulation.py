"""Population simulation — compare persona distributions across countries."""

import numpy as np

from persona_engine import PersonaGenerator

gen = PersonaGenerator()

countries = ["Japan", "Brazil", "United States", "Sweden", "Nigeria"]

print("Country Comparison — Mean persona values (N=100 per country)")
print("=" * 80)
print(f"{'Country':<18} {'Openness':>10} {'Risk Av.':>10} {'Collectiv.':>12} {'Conformity':>12}")
print("-" * 80)

for country in countries:
    personas = gen.synthetic(n=100, country=country, seed=42)
    openness = np.mean([p.personality.openness for p in personas])
    risk_av = np.mean([p.values.risk_aversion for p in personas])
    collectivism = np.mean([p.values.collectivism for p in personas])
    conformity = np.mean([p.behavioral_bias.conformity for p in personas])

    print(f"{country:<18} {openness:>10.3f} {risk_av:>10.3f} {collectivism:>12.3f} {conformity:>12.3f}")

print("\n" + "=" * 80)
print("Note: Risk aversion and collectivism are adjusted by Hofstede cultural dimensions.")
print("Japan has high uncertainty avoidance → higher risk aversion.")
print("Sweden has high individualism → lower collectivism.")
