"""Convert structured Persona objects into natural language prompts for LLMs."""

from __future__ import annotations

from typing import Optional

from jinja2 import Template

from ..schema import Persona

# ── Built-in prompt templates ──────────────────────────────────────────

NARRATIVE_TEMPLATE = Template("""\
You are a {{ age }}-year-old {{ gender }} from {{ country }}\
{% if city_type %} living in a {{ city_type }} area{% endif %}.
{% if education %}Your education level is {{ education }}.{% endif %}\
{% if income %} You have a {{ income }} income.{% endif %}\
{% if occupation %} You work as a {{ occupation }}.{% endif %}\
{% if marital_status %} You are {{ marital_status }}.{% endif %}
{% if has_psychology %}

Personality: \
You are {{ openness_desc }} to new experiences, \
{{ conscientiousness_desc }} organized, \
{{ extraversion_desc }}, \
{{ agreeableness_desc }}, \
and {{ neuroticism_desc }} emotionally stable. \
(MBTI: {{ mbti }})

{% if political %}Your political orientation is {{ political }}.{% endif %}\
{% if risk_desc %} You are {{ risk_desc }}.{% endif %}\
{% if collectivism_desc %} You tend toward {{ collectivism_desc }}.{% endif %}
{% if religiosity_desc %} You are {{ religiosity_desc }}.{% endif %}\
{% if trust_people_desc %} {{ trust_people_desc }}.{% endif %}\
{% if env_desc %} {{ env_desc }}.{% endif %}\
{% if gender_eq_desc %} {{ gender_eq_desc }}.{% endif %}\
{% if immigration_desc %} {{ immigration_desc }}.{% endif %}

Moral foundations: \
{{ care_desc }}, {{ fairness_desc }}, {{ loyalty_desc }}, \
{{ authority_desc }}, {{ purity_desc }}.\
{% endif %}\
""")

BULLET_TEMPLATE = Template("""\
- Age: {{ age }}
- Gender: {{ gender }}
- Country: {{ country }}
{% if city_type %}- City type: {{ city_type }}
{% endif %}\
- Education: {{ education }}
- Income: {{ income }}
- Occupation: {{ occupation }}
- Marital status: {{ marital_status }}
{% if has_psychology %}\
- MBTI: {{ mbti }}
- Openness: {{ openness }}
- Conscientiousness: {{ conscientiousness }}
- Extraversion: {{ extraversion }}
- Agreeableness: {{ agreeableness }}
- Neuroticism: {{ neuroticism }}
- Political orientation: {{ political }}
- Risk aversion: {{ risk_aversion }}
- Collectivism: {{ collectivism }}
- Religiosity: {{ religiosity }}
- Trust in people: {{ trust_in_people }}
- Environmental priority: {{ env_priority }}
- Gender equality: {{ gender_equality }}
- Immigration openness: {{ immigration_openness }}
- Moral care: {{ moral_care }}
- Moral fairness: {{ moral_fairness }}
- Moral loyalty: {{ moral_loyalty }}
- Moral authority: {{ moral_authority }}
- Moral purity: {{ moral_purity }}
- Confirmation bias: {{ confirmation_bias }}
- Conformity: {{ conformity }}
- Trust in authority: {{ trust_in_authority }}
{% endif %}\
""")

MINIMAL_TEMPLATE = Template("""\
{{ age }}y {{ gender }}, {{ country }}, {{ education }}, {{ occupation }}, {{ marital_status }}\
{% if has_psychology %}, {{ political }}, {{ mbti }}. \
Big5: O={{ openness }} C={{ conscientiousness }} E={{ extraversion }} A={{ agreeableness }} N={{ neuroticism }}. \
MF: Ca={{ moral_care }} Fa={{ moral_fairness }} Lo={{ moral_loyalty }} Au={{ moral_authority }} Pu={{ moral_purity }}\
{% endif %}.\
""")


# ── Helper functions ───────────────────────────────────────────────────

def _level_desc(value: float, low: str, mid: str, high: str) -> str:
    if value < 0.35:
        return low
    if value < 0.65:
        return mid
    return high


def _trait_context(persona: Persona) -> dict:
    """Build template context from a Persona. Safe for None psychology fields."""
    d = persona.demographics
    p = persona.personality
    v = persona.values
    b = persona.behavioral_bias
    m = persona.moral_foundations

    ctx: dict = {
        "age": d.age,
        "gender": d.gender.value.replace("_", " "),
        "country": d.country,
        "city_type": d.city_type.value.replace("_", " ") if d.city_type else "",
        "education": d.education.value.replace("_", " "),
        "income": d.income.value.replace("_", " "),
        "occupation": d.occupation.value.replace("_", " "),
        "marital_status": d.marital_status.value.replace("_", " "),
        # Flag for templates
        "has_psychology": persona.has_psychology(),
    }

    if persona.mbti:
        ctx["mbti"] = persona.mbti.value
    else:
        ctx["mbti"] = ""

    if p:
        ctx.update({
            "openness": f"{p.openness:.2f}",
            "conscientiousness": f"{p.conscientiousness:.2f}",
            "extraversion": f"{p.extraversion:.2f}",
            "agreeableness": f"{p.agreeableness:.2f}",
            "neuroticism": f"{p.neuroticism:.2f}",
            "openness_desc": _level_desc(p.openness, "not very open", "moderately open", "highly open"),
            "conscientiousness_desc": _level_desc(p.conscientiousness, "not very", "moderately", "highly"),
            "extraversion_desc": _level_desc(p.extraversion, "introverted", "ambivert", "extroverted"),
            "agreeableness_desc": _level_desc(p.agreeableness, "competitive", "balanced in agreeableness", "very agreeable"),
            "neuroticism_desc": _level_desc(p.neuroticism, "very", "moderately", "not very"),
        })

    if v:
        ctx.update({
            "political": v.political_orientation.value.replace("_", " "),
            "risk_aversion": f"{v.risk_aversion:.2f}",
            "collectivism": f"{v.collectivism:.2f}",
            "religiosity": f"{v.religiosity:.2f}",
            "trust_in_people": f"{v.trust_in_people:.2f}",
            "env_priority": f"{v.env_priority:.2f}",
            "gender_equality": f"{v.gender_equality:.2f}",
            "immigration_openness": f"{v.immigration_openness:.2f}",
            "risk_desc": _level_desc(v.risk_aversion, "risk-seeking", "moderate in risk tolerance", "risk-averse"),
            "collectivism_desc": _level_desc(v.collectivism, "individualism", "a balance of individual and collective values", "collectivism"),
            "religiosity_desc": _level_desc(v.religiosity, "not religious", "moderately religious", "deeply religious"),
            "trust_people_desc": _level_desc(v.trust_in_people, "You are generally distrustful of others", "You have moderate trust in people", "You are highly trusting of others"),
            "env_desc": _level_desc(v.env_priority, "You prioritize economic growth over environmental concerns", "You balance economic and environmental considerations", "You strongly prioritize environmental protection"),
            "gender_eq_desc": _level_desc(v.gender_equality, "You hold traditional views on gender roles", "You have moderate views on gender equality", "You strongly support gender equality"),
            "immigration_desc": _level_desc(v.immigration_openness, "You are restrictive toward immigration", "You have moderate views on immigration", "You are highly open to immigration"),
        })

    if m:
        ctx.update({
            "moral_care": f"{m.care:.2f}",
            "moral_fairness": f"{m.fairness:.2f}",
            "moral_loyalty": f"{m.loyalty:.2f}",
            "moral_authority": f"{m.authority:.2f}",
            "moral_purity": f"{m.purity:.2f}",
            "care_desc": _level_desc(m.care, "low emphasis on care/harm", "moderate care sensitivity", "strong care/harm sensitivity"),
            "fairness_desc": _level_desc(m.fairness, "low fairness concern", "moderate fairness concern", "strong fairness/justice concern"),
            "loyalty_desc": _level_desc(m.loyalty, "low group loyalty", "moderate group loyalty", "strong group loyalty"),
            "authority_desc": _level_desc(m.authority, "low respect for authority", "moderate respect for authority", "strong respect for authority"),
            "purity_desc": _level_desc(m.purity, "low purity/sanctity concern", "moderate purity concern", "strong purity/sanctity concern"),
        })

    if b:
        ctx.update({
            "confirmation_bias": f"{b.confirmation_bias:.2f}",
            "conformity": f"{b.conformity:.2f}",
            "trust_in_authority": f"{b.trust_in_authority:.2f}",
        })

    return ctx


# ── Public API ─────────────────────────────────────────────────────────

def build_prompt(
    persona: Persona,
    style: str = "narrative",
    custom_template: Optional[str] = None,
    include_fields: Optional[list[str]] = None,
) -> str:
    """Convert a Persona to a natural language prompt.

    Args:
        persona: The Persona object.
        style: One of 'narrative', 'bullet', 'minimal'.
        custom_template: A Jinja2 template string (overrides style).
        include_fields: If set, only include these context fields in the template.

    Returns:
        A prompt string suitable for an LLM system message.
    """
    context = _trait_context(persona)

    if include_fields:
        context = {k: v for k, v in context.items() if k in include_fields}

    if custom_template:
        template = Template(custom_template)
    elif style == "bullet":
        template = BULLET_TEMPLATE
    elif style == "minimal":
        template = MINIMAL_TEMPLATE
    else:
        template = NARRATIVE_TEMPLATE

    return template.render(**context).strip()


def build_system_prompt(
    persona: Persona,
    style: str = "narrative",
    include_behavior: bool = True,
    custom_template: Optional[str] = None,
) -> str:
    """Build a complete LLM system prompt: persona description + behavioral hints.

    This is the primary integration point — feed the returned string directly
    as the system message to any LLM API (Claude, GPT, etc.).

    Args:
        persona: The Persona object.
        style: Prompt style ('narrative', 'bullet', 'minimal').
        include_behavior: Whether to append behavioral adaptation hints.
        custom_template: Optional Jinja2 template for the persona part.

    Returns:
        A complete system prompt string ready for LLM API calls.
    """
    from .behavior_adapter import adapt_and_format

    prompt = build_prompt(persona, style=style, custom_template=custom_template)
    if include_behavior:
        prompt += "\n\n" + adapt_and_format(persona)
    return prompt


def build_prompts(
    personas: list[Persona],
    style: str = "narrative",
    custom_template: Optional[str] = None,
) -> list[str]:
    """Convert multiple Personas to prompts."""
    return [build_prompt(p, style=style, custom_template=custom_template) for p in personas]
