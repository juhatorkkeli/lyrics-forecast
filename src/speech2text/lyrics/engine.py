from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from speech2text.errors import RuntimeFailure, UsageError

DEFAULT_MODEL = "small.en"
ACCELERATORS = ("cpu", "cuda")

# Whisper tends to invent text over music; segments this unsure are dropped.
MAX_NO_SPEECH_PROB = 0.85
MIN_AVG_LOGPROB = -1.5


def is_lyric(segment: Any) -> bool:
    return (
        bool(segment.text.strip())
        and segment.no_speech_prob <= MAX_NO_SPEECH_PROB
        and segment.avg_logprob >= MIN_AVG_LOGPROB
    )


class LyricsEngine:
    def __init__(self, whisper_model: Any):
        self._model = whisper_model

    def transcribe(
        self,
        audio: Any,
        duration: Optional[float] = None,
        progress: Optional[Callable[[float], None]] = None,
    ) -> Iterator[Any]:
        try:
            segments, _info = self._model.transcribe(
                audio,
                language="en",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
                condition_on_previous_text=False,
            )
            for segment in segments:
                if progress is not None and duration:
                    progress(min(segment.end / duration, 1.0))
                if is_lyric(segment):
                    yield segment
        except RuntimeError as exc:
            raise RuntimeFailure(
                f"recognition failed ({exc}). Try --accelerator cpu."
            ) from exc


def load_engine(
    model: str = DEFAULT_MODEL,
    accelerator: str = "cpu",
    status: Callable[[str], None] = lambda _msg: None,
) -> LyricsEngine:
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model

    needs_download = False
    if not Path(model).is_dir():
        try:
            download_model(model, local_files_only=True)
        except ValueError as exc:
            raise UsageError(f"unknown model '{model}'. {exc}") from exc
        except Exception:
            needs_download = True
    status("Downloading model (first run only)..." if needs_download else "Loading model...")

    compute_type = "int8_float16" if accelerator == "cuda" else "int8"
    try:
        return LyricsEngine(WhisperModel(model, device=accelerator, compute_type=compute_type))
    except ValueError as exc:
        raise UsageError(f"unknown model '{model}'. {exc}") from exc
    except Exception as exc:
        raise RuntimeFailure(
            f"cannot load model '{model}' ({exc}). Check your internet connection, "
            "pass --model with a local directory, or try --accelerator cpu."
        ) from exc
