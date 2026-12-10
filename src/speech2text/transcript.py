from dataclasses import dataclass
from datetime import datetime
from typing import Optional, TextIO

from speech2text.errors import UsageError


@dataclass(frozen=True)
class TranscriptEntry:
    text: str
    timestamp: datetime
    sequence: int


def open_output_file(path: str) -> TextIO:
    try:
        return open(path, "a", encoding="utf-8")
    except OSError as exc:
        raise UsageError(f"cannot write to '{path}': {exc.strerror.lower()}.") from exc


class TranscriptWriter:
    def __init__(self, stdout: TextIO, file: Optional[TextIO] = None):
        self._stdout = stdout
        self._file = file
        self._count = 0

    def write(self, text: Optional[str]) -> Optional[TranscriptEntry]:
        text = (text or "").strip()
        if not text:
            return None
        self._count += 1
        entry = TranscriptEntry(text, datetime.now(), self._count)
        print(text, file=self._stdout, flush=True)
        if self._file is not None:
            print(text, file=self._file, flush=True)
        return entry

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
