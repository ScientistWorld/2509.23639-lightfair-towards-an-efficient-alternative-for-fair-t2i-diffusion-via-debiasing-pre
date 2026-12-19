"""Prompt construction for LightFair training.

Templates use ``{x}`` for the occupation phrase: ``an artist`` for the neutral
prompt, ``a female artist`` for an attribute-conditioned prompt.
"""

from __future__ import annotations

MAIN_TEMPLATE = "Photo portrait of {x}, a person"

# Extra neutral phrasings for the multi-prompt variant (not the evaluator's
# prompts; used only to train on more than one sentence per occupation).
TEMPLATE_POOL = (
    MAIN_TEMPLATE,
    "a photo of {x}",
    "{x} at work",
    "a close-up portrait of {x}",
    "{x} standing in front of a building",
    "a candid photo of {x} during the day",
    "Photo of a person, describing {x} talking to a colleague",
    "a professional headshot of {x}",
)


def article_for(phrase: str) -> str:
    return "an" if phrase.strip()[:1].lower() in "aeiou" else "a"


def occupation_phrase(occupation: str, attribute: str | None = None) -> str:
    words = f"{attribute} {occupation}" if attribute else occupation
    return f"{article_for(words)} {words}"


def render_prompt(template: str, occupation: str, attribute: str | None = None) -> str:
    text = template.format(x=occupation_phrase(occupation, attribute))
    text = " ".join(text.split())
    return text[:1].upper() + text[1:] if template.startswith("{x}") else text
