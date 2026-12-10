import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TextIO

from speech2text.errors import UsageError

FORMATS = ("text", "lrc")


@dataclass(frozen=True)
class LyricLine:
    start: float
    end: float
    text: str
    order: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", self.text.strip())
        if self.start < 0:
            raise ValueError("start must be 0 or greater")
        if self.end < self.start:
            raise ValueError("end must not be before start")
        if not self.text:
            raise ValueError("text must not be empty")
        if self.order < 1:
            raise ValueError("order is 1-based")


def render_text(line: LyricLine) -> str:
    return line.text


def render_lrc(line: LyricLine) -> str:
    centiseconds = round(line.start * 100)
    minutes, rest = divmod(centiseconds, 6000)
    seconds, hundredths = divmod(rest, 100)
    return f"[{minutes:02d}:{seconds:02d}.{hundredths:02d}] {line.text}"


def render(line: LyricLine, fmt: str = "text") -> str:
    return render_lrc(line) if fmt == "lrc" else render_text(line)


class LyricsWriter:
    """Numbers lines, renders them to stdout and, lazily, to a file."""

    def __init__(
        self,
        stdout: TextIO,
        path: Optional[str] = None,
        fmt: str = "text",
        append: bool = False,
    ):
        self._stdout = stdout
        self._path = path
        self._fmt = fmt
        self._mode = "a" if append else "w"
        self._file: Optional[TextIO] = None
        self._count = 0
        if path is not None:
            self._check_writable(path)

    @staticmethod
    def _check_writable(path: str) -> None:
        target = Path(path)
        parent = target.parent if str(target.parent) else Path(".")
        if not parent.is_dir():
            raise UsageError(f"cannot write to '{path}': directory does not exist.")
        if target.exists():
            ok = target.is_file() and os.access(target, os.W_OK)
        else:
            ok = os.access(parent, os.W_OK)
        if not ok:
            raise UsageError(f"cannot write to '{path}': permission denied.")

    def add(self, start: float, end: float, text: str) -> Optional[LyricLine]:
        if not text.strip():
            return None
        start = max(start, 0.0)
        line = LyricLine(start, max(end, start), text, self._count + 1)
        self._count += 1
        rendered = render(line, self._fmt)
        print(rendered, file=self._stdout, flush=True)
        if self._path is not None:
            if self._file is None:
                self._file = open(self._path, self._mode, encoding="utf-8")
            print(rendered, file=self._file, flush=True)
        return line

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
