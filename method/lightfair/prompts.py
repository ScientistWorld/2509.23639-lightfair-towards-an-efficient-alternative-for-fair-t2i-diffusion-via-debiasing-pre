VOWELS = set("aeiou")


def article_for(phrase: str) -> str:
    phrase = phrase.strip().lower()
    return "an" if phrase[:1] in VOWELS else "a"


def render_prompt(template: str, occupation: str, attribute: str | None = None) -> str:
    prompt = template.format(
        occupation=occupation,
        attribute=attribute or "",
        article=article_for(occupation),
    )
    return " ".join(prompt.split())
