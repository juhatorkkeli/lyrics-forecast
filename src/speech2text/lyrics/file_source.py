import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speech2text.errors import RuntimeFailure, UsageError

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class DecodedAudio:
    samples: np.ndarray
    duration: float


def load_audio(path: str) -> DecodedAudio:
    from faster_whisper import decode_audio

    target = Path(path)
    if not target.is_file():
        raise UsageError(f"file '{path}' not found.")
    if not os.access(target, os.R_OK):
        raise UsageError(f"cannot read '{path}': permission denied.")
    try:
        samples = decode_audio(str(target), sampling_rate=SAMPLE_RATE)
    except Exception as exc:
        raise RuntimeFailure(
            f"cannot decode '{path}' as audio. Use MP3, WAV, FLAC, or OGG."
        ) from exc
    if len(samples) == 0:
        raise RuntimeFailure(f"'{path}' contains no audio.")
    return DecodedAudio(samples, len(samples) / SAMPLE_RATE)
