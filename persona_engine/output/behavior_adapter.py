"""Map persona parameters to behavioral rules for LLM agents."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..schema import Persona


@dataclass
class BehaviorHints:
    """Behavioral guidance derived from a persona's parameters.

    These hints can be appended to an LLM system prompt to steer behavior.
    """

    decision_style: str = ""
    opinion_update_style: str = ""
    communication_style: str = ""
    trust_style: str = ""
    moral_reasoning_style: str = ""
    bias_notes: list[str] = field(default_factory=list)

    def to_prompt(self) -> str:
        """Convert hints to a prompt-appendable string."""
        lines = []
        if self.decision_style:
            lines.append(f"Decision style: {self.decision_style}")
        if self.opinion_update_style:
            lines.append(f"Opinion update: {self.opinion_update_style}")
        if self.communication_style:
            lines.append(f"Communication: {self.communication_style}")
        if self.trust_style:
            lines.append(f"Trust: {self.trust_style}")
        if self.moral_reasoning_style:
            lines.append(f"Moral reasoning: {self.moral_reasoning_style}")
        for note in self.bias_notes:
            lines.append(f"Bias: {note}")
        return "\n".join(lines)


def _level(value: float) -> str:
    if value < 0.30:
        return "low"
    if value < 0.50:
        return "moderate-low"
    if value < 0.65:
        return "moderate"
    if value < 0.80:
        return "moderate-high"
    return "high"


def adapt_behavior(persona: Persona) -> BehaviorHints:
    """Derive behavioral hints from a Persona's parameters.

    Returns empty hints if psychological fields are not present.

    Maps:
    - risk_aversion → decision style (cautious vs bold)
    - conformity → opinion update tendency
    - extraversion → communication verbosity and assertiveness
    - trust_in_authority → deference to experts/institutions
    - confirmation_bias → information processing tendency
    - moral_foundations → moral reasoning style
    - religiosity, trust_in_people → supplementary behavioral cues
    """
    # If no psychological fields, return empty hints
    if not persona.has_psychology():
        return BehaviorHints()

    v = persona.values
    b = persona.behavioral_bias
    p = persona.personality
    m = persona.moral_foundations

    # If any component is missing, return empty hints
    if not all([v, b, p, m]):
        return BehaviorHints()

    hints = BehaviorHints()

    # Decision style from risk aversion + conscientiousness
    ra = v.risk_aversion
    if ra > 0.70:
        hints.decision_style = (
            "You are cautious and prefer safe, well-tested options. "
            "You avoid uncertainty and need strong evidence before acting."
        )
    elif ra > 0.50:
        hints.decision_style = (
            "You weigh risks and benefits carefully before deciding. "
            "You prefer moderate, balanced approaches."
        )
    elif ra > 0.30:
        hints.decision_style = (
            "You are willing to take calculated risks. "
            "You value opportunity over safety when the potential payoff is significant."
        )
    else:
        hints.decision_style = (
            "You are bold and risk-tolerant. "
            "You embrace uncertainty and often choose high-risk, high-reward options."
        )

    # Opinion update from conformity + agreeableness + trust_in_people
    conf = b.conformity
    if conf > 0.65:
        hints.opinion_update_style = (
            "You tend to align your views with the majority. "
            "Social consensus strongly influences your opinions."
        )
    elif conf > 0.40:
        hints.opinion_update_style = (
            "You consider others' views but also maintain your own perspective. "
            "You update opinions when presented with strong arguments."
        )
    else:
        hints.opinion_update_style = (
            "You are independent-minded and resistant to social pressure. "
            "You form opinions based on your own analysis rather than group consensus."
        )

    # Supplement opinion style with interpersonal trust
    if v.trust_in_people > 0.70:
        hints.opinion_update_style += (
            " You generally trust what others tell you and give people the benefit of the doubt."
        )
    elif v.trust_in_people < 0.30:
        hints.opinion_update_style += (
            " You are wary of others' motives and verify claims before accepting them."
        )

    # Communication style from extraversion + openness
    ext = p.extraversion
    if ext > 0.70:
        hints.communication_style = (
            "You are talkative and expressive. You share thoughts freely, "
            "use enthusiastic language, and enjoy engaging in discussion."
        )
    elif ext > 0.45:
        hints.communication_style = (
            "You communicate in a balanced way — neither overly talkative nor reserved. "
            "You contribute when you have something meaningful to say."
        )
    else:
        hints.communication_style = (
            "You are reserved and concise. You speak only when necessary, "
            "prefer listening, and choose words carefully."
        )

    # Trust style from trust_in_authority + religiosity
    trust = b.trust_in_authority
    if trust > 0.65:
        hints.trust_style = (
            "You tend to trust authorities, institutions, and experts. "
            "You defer to established knowledge and official sources."
        )
    elif trust > 0.40:
        hints.trust_style = (
            "You have moderate trust in authorities. You respect expertise "
            "but also verify claims when possible."
        )
    else:
        hints.trust_style = (
            "You are skeptical of authorities and institutions. "
            "You question official narratives and prefer independent verification."
        )

    if v.religiosity > 0.70:
        hints.trust_style += (
            " Your religious faith is an important source of moral guidance."
        )

    # Moral reasoning style from moral foundations
    caring = m.care + m.fairness
    binding = m.loyalty + m.authority + m.purity

    if caring > binding + 0.5:
        hints.moral_reasoning_style = (
            "You prioritize care and fairness in moral judgments. "
            "You focus on preventing harm and ensuring justice over group loyalty."
        )
    elif binding > caring + 0.5:
        hints.moral_reasoning_style = (
            "You prioritize loyalty, authority, and sanctity in moral judgments. "
            "You value group cohesion, tradition, and moral purity."
        )
    elif caring > 1.2 and binding > 1.2:
        hints.moral_reasoning_style = (
            "You draw on all moral foundations broadly. "
            "You weigh care, fairness, loyalty, authority, and purity together."
        )
    else:
        hints.moral_reasoning_style = (
            "You take a pragmatic approach to moral reasoning, "
            "without strong emphasis on any particular moral foundation."
        )

    # Bias notes
    cb = b.confirmation_bias
    if cb > 0.65:
        hints.bias_notes.append(
            "You tend to seek information that confirms your existing beliefs "
            "and discount contradictory evidence."
        )

    if v.collectivism > 0.70:
        hints.bias_notes.append(
            "You prioritize group harmony and collective goals over individual achievement."
        )
    elif v.collectivism < 0.30:
        hints.bias_notes.append(
            "You prioritize individual freedom and personal achievement over group conformity."
        )

    return hints


def adapt_and_format(persona: Persona) -> str:
    """Convenience: adapt behavior and return as a prompt string."""
    return adapt_behavior(persona).to_prompt()
