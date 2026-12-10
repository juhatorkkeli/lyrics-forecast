import re

_TRAILING_WORD = re.compile(r"[A-Za-z'\u2019]+\Z")
_LETTER = re.compile(r"[A-Za-z]")


def split_text(text: str) -> tuple[str, str]:
    """Split typed text into the finished context and the word fragment being typed (may be empty)."""
    match = _TRAILING_WORD.search(text)
    if match is None or _LETTER.search(match.group()) is None:
        return text, ""
    return text[: match.start()], match.group()


def insert_suggestion(text: str, word: str) -> str:
    """Add `word` and a trailing space so the next suggestions are for the following word."""
    context, fragment = split_text(text)
    if fragment:
        return f"{context}{word} "
    if text == "" or text[-1].isspace():
        return f"{text}{word} "
    return f"{text} {word} "
