import argparse
import sys
from typing import Optional, Sequence, TextIO

from speech2text.audio import Microphone, list_input_devices, resolve_device
from speech2text.errors import Speech2TextError, UsageError
from speech2text.lyrics.engine import ACCELERATORS, DEFAULT_MODEL, load_engine
from speech2text.lyrics.file_source import load_audio
from speech2text.lyrics.formats import FORMATS, LyricsWriter
from speech2text.lyrics.live import LiveTranscriber
from speech2text.lyrics.system_audio import use_system_audio

PROGRESS_STEP = 5  # percent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lyrics",
        description="Transcribe English lyrics from a music file or live audio.",
    )
    parser.add_argument("file", nargs="?", help="music file (MP3, WAV, FLAC, OGG)")
    parser.add_argument("--live", action="store_true", help="transcribe live audio")
    parser.add_argument("--source", choices=("mic", "system"), help="live source (default: mic)")
    parser.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    parser.add_argument("-d", "--device", help="live input device index or name substring")
    parser.add_argument("--format", choices=FORMATS, default="text", help="output format")
    parser.add_argument("-o", "--output", help="also write the lyrics to this file")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="model name or directory")
    parser.add_argument("--accelerator", choices=ACCELERATORS, default="cpu")
    return parser


def _list_devices(stdout: TextIO, stderr: TextIO) -> None:
    devices = list_input_devices()
    if not devices:
        print("no input devices found.", file=stderr)
    for device in devices:
        suffix = "  (default)" if device.is_default else ""
        print(f"{device.index}  {device.name}{suffix}", file=stdout)


def _validate_usage(args: argparse.Namespace) -> None:
    if args.file and args.live:
        raise UsageError("give either a FILE or --live, not both.")
    if not args.file and not args.live:
        raise UsageError("give a FILE or --live.")
    if not args.live and (args.source or args.device):
        raise UsageError("--source and --device only apply with --live.")


def _status(stderr: TextIO):
    return lambda message: print(message, file=stderr, flush=True)


def _transcribe_file(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> None:
    writer = LyricsWriter(stdout, args.output, args.format)
    try:
        audio = load_audio(args.file)
        engine = load_engine(args.model, args.accelerator, _status(stderr))

        reported = -PROGRESS_STEP

        def progress(fraction: float) -> None:
            nonlocal reported
            percent = int(fraction * 100)
            if percent >= reported + PROGRESS_STEP:
                reported = percent
                print(f"Transcribing... {percent}%", file=stderr, flush=True)

        print("Transcribing... 0%", file=stderr, flush=True)
        for segment in engine.transcribe(audio.samples, audio.duration, progress):
            writer.add(segment.start, segment.end, segment.text)
        progress(1.0)
        print("Done.", file=stderr, flush=True)
    finally:
        writer.close()


def _transcribe_live(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> None:
    writer = LyricsWriter(stdout, args.output, args.format, append=True)
    try:
        device = None
        if args.source == "system":
            device = use_system_audio(list_input_devices())
        if args.device:
            device = resolve_device(list_input_devices(), args.device)

        engine = load_engine(args.model, args.accelerator, _status(stderr))
        live = LiveTranscriber(engine)

        def emit(segments) -> None:
            for segment in segments:
                writer.add(segment.start, segment.end, segment.text)

        with Microphone(device) as microphone:
            print("Listening... (Ctrl+C to stop)", file=stderr, flush=True)
            try:
                for chunk in microphone.chunks():
                    emit(live.feed(chunk))
            except KeyboardInterrupt:
                pass
            emit(live.finish())
        print("Stopped.", file=stderr, flush=True)
    finally:
        writer.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.list_devices:
            _list_devices(sys.stdout, sys.stderr)
            return 0
        _validate_usage(args)
        if args.live:
            _transcribe_live(args, sys.stdout, sys.stderr)
        else:
            _transcribe_file(args, sys.stdout, sys.stderr)
    except Speech2TextError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130
    return 0
