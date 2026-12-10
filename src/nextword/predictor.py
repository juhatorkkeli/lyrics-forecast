from dataclasses import dataclass

import torch

from nextword.artifacts import LoadedModel, load_model_dir
from nextword.editing import split_text
from nextword.text import SPECIALS, tokenize

MAX_SUGGESTIONS = 10


@dataclass(frozen=True)
class Suggestion:
    word: str
    probability: float


class Predictor:
    def __init__(self, loaded: LoadedModel):
        self._model = loaded.model
        self._vocab = loaded.vocab
        self._context = loaded.hyperparameters.context

    @classmethod
    def load(cls, model_dir: str) -> "Predictor":
        return cls(load_model_dir(model_dir))

    @torch.inference_mode()
    def suggest(self, text: str, k: int = 5) -> list[Suggestion]:
        if not 1 <= k <= MAX_SUGGESTIONS:
            raise ValueError(f"k must be between 1 and {MAX_SUGGESTIONS}")

        context, fragment = split_text(text)
        ids = self._vocab.encode(tokenize(context))[-self._context :]
        logits, _ = self._model(torch.tensor([ids], dtype=torch.long))
        scores = logits[0, -1].float()
        scores[: len(SPECIALS)] = float("-inf")

        if fragment:
            allowed = self._vocab.ids_with_prefix(fragment.lower().replace("\u2019", "'"))
            if not allowed:
                return []
            mask = torch.full_like(scores, float("-inf"))
            mask[allowed] = 0.0
            scores = scores + mask

        probabilities = torch.softmax(scores, dim=-1)
        available = int((probabilities > 0).sum())
        top = probabilities.topk(min(k, available))
        return [
            Suggestion(self._vocab.words[i], float(p))
            for p, i in zip(top.values.tolist(), top.indices.tolist())
        ]
