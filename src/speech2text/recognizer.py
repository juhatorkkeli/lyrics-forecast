import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from speech2text.audio import SAMPLE_RATE
from speech2text.errors import RuntimeFailure, UsageError

DEFAULT_LANGUAGE = "en-us"
MODEL_LIST_URL = "https://alphacephei.com/vosk/models/model-list.json"
DOWNLOAD_DIR = Path.home() / ".cache" / "vosk"


class PhraseRecognizer:
    """Turns a streaming engine into a source of finished phrases."""

    def __init__(self, engine: Any):
        self._engine = engine

    def accept(self, chunk: bytes) -> Optional[str]:
        if self._engine.AcceptWaveform(chunk):
            return self._text(self._engine.Result())
        return None

    def flush(self) -> Optional[str]:
        return self._text(self._engine.FinalResult())

    @staticmethod
    def _text(raw: str) -> Optional[str]:
        return json.loads(raw).get("text", "").strip() or None


@dataclass(frozen=True)
class ModelChoice:
    kind: str  # "path" or "name"
    value: str
    needs_download: bool = False


def _model_dirs() -> list[Path]:
    import vosk

    return [Path(d) for d in vosk.MODEL_DIRS if d is not None and Path(d).exists()]


def _fetch_model_list() -> list[dict]:
    import requests

    try:
        response = requests.get(MODEL_LIST_URL, timeout=10)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeFailure(
            f"cannot download the model list ({exc}). Check your internet connection "
            "or pass --model with a local model directory."
        ) from exc


def resolve_model(
    language: str,
    model: Optional[str] = None,
    model_dirs: Optional[list[Path]] = None,
    fetch_model_list: Callable[[], list[dict]] = _fetch_model_list,
) -> ModelChoice:
    dirs = _model_dirs() if model_dirs is None else model_dirs

    if model is not None:
        if Path(model).is_dir():
            return ModelChoice("path", model)
        for directory in dirs:
            if (directory / model).is_dir():
                return ModelChoice("name", model)
        if not any(m["name"] == model for m in fetch_model_list()):
            raise UsageError(
                f"unknown model '{model}'. Pass a local model directory or a name "
                "from https://alphacephei.com/vosk/models."
            )
        return ModelChoice("name", model, needs_download=True)

    pattern = re.compile(rf"vosk-model(-small)?-{re.escape(language)}-\d")
    for directory in dirs:
        for entry in sorted(directory.iterdir()):
            if pattern.match(entry.name):
                return ModelChoice("name", entry.name)

    models = fetch_model_list()
    for m in models:
        if (
            m["lang"] == language
            and m["type"] == "small"
            and str(m["obsolete"]).lower() == "false"
        ):
            return ModelChoice("name", m["name"], needs_download=True)

    known = sorted({m["lang"] for m in models if str(m["obsolete"]).lower() == "false"})
    raise UsageError(f"unsupported language '{language}'. Supported: {', '.join(known)}.")


def load_recognizer(
    language: str = DEFAULT_LANGUAGE,
    model: Optional[str] = None,
    status: Callable[[str], None] = lambda _msg: None,
) -> PhraseRecognizer:
    choice = resolve_model(language, model)
    status(
        "Downloading model (first run only)..."
        if choice.needs_download
        else "Loading model..."
    )
    import vosk

    vosk.SetLogLevel(-1)
    try:
        if choice.kind == "path":
            vosk_model = vosk.Model(model_path=choice.value)
        else:
            vosk_model = vosk.Model(model_name=choice.value)
    except (Exception, SystemExit) as exc:
        raise RuntimeFailure(
            f"cannot load model '{choice.value}' ({exc}). Check your internet "
            "connection or pass --model with a local model directory."
        ) from exc
    return PhraseRecognizer(vosk.KaldiRecognizer(vosk_model, SAMPLE_RATE))
