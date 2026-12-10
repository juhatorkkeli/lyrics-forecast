import bisect
from typing import Iterable, Mapping

from nextword.text import BOS, NL, PAD, SPECIALS, UNK

DEFAULT_SIZE = 20000

PAD_ID, UNK_ID, BOS_ID, NL_ID = range(4)


class Vocabulary:
    def __init__(self, words: list[str]):
        if tuple(words[: len(SPECIALS)]) != SPECIALS:
            raise ValueError("vocabulary must start with the special tokens")
        self.words = list(words)
        self.index = {word: i for i, word in enumerate(self.words)}
        real = sorted(
            (word, i) for i, word in enumerate(self.words) if i >= len(SPECIALS)
        )
        self._sorted_words = [word for word, _ in real]
        self._sorted_ids = [i for _, i in real]

    @property
    def size(self) -> int:
        return len(self.words)

    @classmethod
    def build(cls, counts: Mapping[str, int], size: int = DEFAULT_SIZE) -> "Vocabulary":
        keep = max(size - len(SPECIALS), 0)
        ranked = sorted(
            (w for w in counts if w not in SPECIALS), key=lambda w: (-counts[w], w)
        )
        return cls(list(SPECIALS) + ranked[:keep])

    def encode(self, tokens: Iterable[str]) -> list[int]:
        unk = self.index[UNK]
        return [self.index.get(token, unk) for token in tokens]

    def ids_with_prefix(self, prefix: str) -> list[int]:
        start = bisect.bisect_left(self._sorted_words, prefix)
        ids = []
        for position in range(start, len(self._sorted_words)):
            if not self._sorted_words[position].startswith(prefix):
                break
            ids.append(self._sorted_ids[position])
        return ids

    def to_json(self) -> dict:
        return {"words": self.words}

    @classmethod
    def from_json(cls, data: dict) -> "Vocabulary":
        return cls(list(data["words"]))
