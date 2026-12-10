from dataclasses import dataclass, field
from typing import Any, Optional

from nextword.editing import split_text
from nextword.errors import ModelDamaged, ModelNotFound
from nextword.predictor import MAX_SUGGESTIONS, Predictor, Suggestion

READY = "Ready."
TRAIN_COMMAND = "uv run nextword-train"
DEFAULT_COUNT = 5


def format_label(suggestion: Suggestion) -> str:
    percent = suggestion.probability * 100
    return f"{suggestion.word}  {'<1' if percent < 0.5 else round(percent)}%"


def clamp_count(value: Any) -> int:
    try:
        number = round(float(value))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_COUNT
    return max(1, min(MAX_SUGGESTIONS, number))


@dataclass
class SuggestionResult:
    suggestions: list[Suggestion] = field(default_factory=list)
    status: str = READY


class SuggestionService:
    """Wraps a predictor, or the reason there is none, and turns outcomes into page messages."""

    def __init__(self, predictor: Optional[Any], problem: Optional[str] = None):
        self._predictor = predictor
        self._problem = problem

    @classmethod
    def from_predictor(cls, predictor: Any) -> "SuggestionService":
        return cls(predictor)

    @classmethod
    def load(cls, model_dir: str) -> "SuggestionService":
        try:
            return cls(Predictor.load(model_dir))
        except ModelNotFound:
            return cls(
                None,
                f"No trained model found in '{model_dir}'. Train one first with: {TRAIN_COMMAND}",
            )
        except ModelDamaged as exc:
            return cls(
                None,
                f"The saved model is damaged or from an incompatible version ({exc}). "
                f"Train it again with: {TRAIN_COMMAND}",
            )

    @property
    def ready(self) -> bool:
        return self._predictor is not None

    @property
    def problem(self) -> Optional[str]:
        return self._problem

    def suggest(self, text: str, k: int) -> SuggestionResult:
        if self._predictor is None:
            return SuggestionResult([], self._problem or "No model available.")
        try:
            suggestions = self._predictor.suggest(text, k)
        except Exception as exc:  # the page must stay usable whatever goes wrong
            return SuggestionResult([], f"Could not make suggestions: {exc}")
        if not suggestions:
            _, fragment = split_text(text)
            if fragment:
                return SuggestionResult([], f"No word starts with '{fragment}'.")
            return SuggestionResult([], "No suggestions available.")
        return SuggestionResult(suggestions, READY)
