# speech2text

Listens to a microphone and prints recognized speech, one phrase per line. Recognition runs locally (Vosk) and works offline after the first model download.

## Prerequisites

- Linux with a microphone
- PortAudio: `sudo apt install libportaudio2`
- [uv](https://docs.astral.sh/uv/)

## Install

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Usage

```bash
uv run speech2text                          # default microphone, English
uv run speech2text --list-devices
uv run speech2text --device 2               # index or unique name substring
uv run speech2text --language de --output transcript.txt
```

| Option | Description |
|--------|-------------|
| `--list-devices` | List input devices and exit |
| `-d, --device` | Input device index or name substring |
| `-l, --language` | Spoken language code (default `en-us`) |
| `-m, --model` | Model name or local model directory |
| `-o, --output` | Append phrases to a file as well |

Phrases go to stdout; status and errors go to stderr. Press Ctrl+C to stop. Exit codes: 0 success, 1 runtime failure, 2 invalid usage. See [specs/001-mic-speech-to-text/contracts/cli.md](specs/001-mic-speech-to-text/contracts/cli.md).

## Lyrics from music (`lyrics`)

Transcribes English lyrics from a music file or live audio using a local Whisper model (`small.en` by default, downloaded on first use).

```bash
uv run lyrics song.mp3 --output lyrics.txt
uv run lyrics song.mp3 --format lrc --output song.lrc
uv run lyrics --live --source system        # whatever the computer is playing
uv run lyrics --live --source mic --device 2
```

| Option | Description |
|--------|-------------|
| `FILE` | Music file (MP3, WAV, FLAC, OGG) |
| `--live` | Transcribe live audio instead of a file |
| `--source mic\|system` | Live source (default `mic`); `system` needs `pactl` (`sudo apt install pulseaudio-utils`) |
| `--list-devices`, `-d` | List or select input devices (live) |
| `--format text\|lrc` | Plain lines or `[mm:ss.xx] text` |
| `-o, --output` | Also write the lyrics to a file |
| `-m, --model` | Whisper model name or directory, e.g. `medium.en` for better accuracy |
| `--accelerator cpu\|cuda` | `cuda` needs NVIDIA cuBLAS and cuDNN 9 for CUDA 12 |

Accuracy on music is lower than on plain speech and depends on how loud the instruments are. See [specs/002-music-lyrics-transcription/contracts/cli.md](specs/002-music-lyrics-transcription/contracts/cli.md).

## Next-word suggestions (`nextword-train`, `nextword-ui`)

Trains a small neural language model on the English songs in `data-original/lyrics-data.csv` and suggests the next word while you write lyrics. Everything runs locally.

Install the extra dependencies (PyTorch is large: several GB with the bundled CUDA libraries):

```bash
uv pip install -e ".[ml,dev]"
```

```bash
uv run nextword-train --sample 2000 --epochs 2 --out /tmp/nw_quick   # quick check, about a minute
uv run nextword-train                                                # full training, up to 90 minutes
uv run nextword-ui                                                   # opens http://127.0.0.1:8080
```

| `nextword-train` option | Description |
|-------------------------|-------------|
| `--data-dir` | Folder with `lyrics-data.csv` (read-only, default `data-original`) |
| `--out` | Where the model and report are saved (default `models/next_word`) |
| `--sample N` | Use only the first N unique English songs |
| `--seed` | Seed for the song split (default 42) |
| `--epochs`, `--time-limit MIN` | Training budget (defaults 10 epochs, 90 minutes) |
| `--vocab-size` | Vocabulary size (default 20000) |
| `--learning-rate`, `--dropout`, `--hidden` | LSTM settings (defaults 2e-3, 0.3, 512; the saved model used 3e-3, 0.15, 512) |
| `--ngram-order`, `--ngram-min-count` | N-gram comparison model (defaults 4 and 1) |
| `--device auto\|cpu\|cuda` | Where to train |

Songs are split by whole song into train, validation, and test sets; `models/next_word/report.md` shows top-1 and top-5 accuracy of the model against a most-frequent-words baseline on songs it never saw. An existing model is replaced only after a complete new one is saved. The processed-song cache lives in `data/processed/` (override with `NEXTWORD_CACHE_DIR`).

`nextword-train` also trains an n-gram language model with Kneser-Ney smoothing (`src/nextword/ngram.py`) as a comparison method and adds a "Method comparison" table (baseline, n-gram, LSTM) to the report; the n-gram is saved as `ngram.npz`. To add it to a model that is already trained without retraining the LSTM, run `uv run nextword-ngram [--model-dir models/next_word] [--order 4] [--min-count 1]` (a few minutes).

`nextword-ui` takes `--model`, `--host` (default `127.0.0.1`, local only), `--port`, and `--no-browser`. Type lyrics, click a suggestion to add it, and choose how many suggestions to show (1 to 10). While you are part-way through a word, suggestions complete it. Contracts: [specs/003-next-word-prediction/contracts/cli.md](specs/003-next-word-prediction/contracts/cli.md).

Lyrics are copyrighted. The data and the trained model are for local use and are not meant to be redistributed. `data/` and `models/` are git-ignored. Suggestions are not filtered, so they can include explicit words from the data.

## Tests

```bash
uv run pytest
```
