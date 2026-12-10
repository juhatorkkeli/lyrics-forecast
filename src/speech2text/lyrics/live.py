from dataclasses import dataclass
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
PASS_INTERVAL = 4.0  # seconds of new audio between recognition passes
COMMIT_MARGIN = 1.5  # a line is final only if it ends this far before the buffer end
MAX_BUFFER = 25.0  # beyond this, everything is committed to bound CPU use
KEEP_ON_SILENCE = 2.0  # audio kept when a pass finds no lyrics, so a starting word is not cut


@dataclass(frozen=True)
class LiveSegment:
    start: float
    end: float
    text: str


class LiveTranscriber:
    """Rolling-window transcription: commits each lyric line once it is stable."""

    def __init__(self, engine: Any):
        self._engine = engine
        self._buffer = np.zeros(0, dtype=np.float32)
        self._offset = 0.0  # session time of buffer[0]
        self._new_seconds = 0.0

    def feed(self, pcm: bytes) -> list[LiveSegment]:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self._buffer = np.concatenate([self._buffer, samples])
        self._new_seconds += len(samples) / SAMPLE_RATE
        if self._new_seconds < PASS_INTERVAL:
            return []
        return self._run_pass(final=False)

    def finish(self) -> list[LiveSegment]:
        return self._run_pass(final=True)

    def _run_pass(self, final: bool) -> list[LiveSegment]:
        self._new_seconds = 0.0
        if len(self._buffer) == 0:
            return []
        buffer_seconds = len(self._buffer) / SAMPLE_RATE
        force = final or buffer_seconds > MAX_BUFFER

        committed: list[LiveSegment] = []
        last_end = 0.0
        seen_any = False
        for segment in self._engine.transcribe(self._buffer):
            seen_any = True
            if not force and segment.end > buffer_seconds - COMMIT_MARGIN:
                break
            committed.append(
                LiveSegment(segment.start + self._offset, segment.end + self._offset, segment.text)
            )
            last_end = segment.end

        if committed:
            self._trim(last_end)
        elif not seen_any:
            self._trim(max(buffer_seconds - KEEP_ON_SILENCE, 0.0))
        return committed

    def _trim(self, seconds: float) -> None:
        cut = min(int(seconds * SAMPLE_RATE), len(self._buffer))
        self._buffer = self._buffer[cut:]
        self._offset += cut / SAMPLE_RATE
