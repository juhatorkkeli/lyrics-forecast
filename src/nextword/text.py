import re

NORMALIZATION_VERSION = 1

PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
NL = "<nl>"
SPECIALS = (PAD, UNK, BOS, NL)

_SECTION = re.compile(r"\[[^\]\n]*\]")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


def tokenize(text: str) -> list[str]:
    """Words and `<nl>` markers, starting with `<bos>`; used for training and typed text."""
    text = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    text = _SECTION.sub(" ", text)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    tokens = [BOS]
    for line in lines:
        words = _WORD.findall(line)
        if not words:
            continue
        if tokens[-1] != BOS:
            tokens.append(NL)
        tokens.extend(words)

    # A trailing line break means the next word starts a new line.
    if tokens[-1] != BOS and text.rstrip(" \t").endswith("\n"):
        tokens.append(NL)
    return tokens


def count_words(tokens: list[str]) -> int:
    return sum(1 for token in tokens if token not in SPECIALS)
