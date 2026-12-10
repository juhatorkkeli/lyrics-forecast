import argparse
import sys
from typing import Optional, Sequence, TextIO

from speech2text.audio import Microphone, list_input_devices, resolve_device
from speech2text.errors import Speech2TextError
from speech2text.recognizer import DEFAULT_LANGUAGE, load_recognizer
from speech2text.transcript import TranscriptWriter, open_output_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speech2text",
        description="Listen to a microphone and print recognized speech.",
    )
    parser.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    parser.add_argument("-d", "--device", help="input device index or unique name substring")
    parser.add_argument(
        "-l", "--language", default=DEFAULT_LANGUAGE, help=f"spoken language (default: {DEFAULT_LANGUAGE})"
    )
    parser.add_argument("-m", "--model", help="model name or local model directory")
    parser.add_argument("-o", "--output", help="append recognized phrases to this file")
    return parser


def _list_devices(stdout: TextIO, stderr: TextIO) -> None:
    devices = list_input_devices()
    if not devices:
        print("no input devices found.", file=stderr)
    for device in devices:
        suffix = "  (default)" if device.is_default else ""
        print(f"{device.index}  {device.name}{suffix}", file=stdout)


def _listen(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> None:
    output = open_output_file(args.output) if args.output else None
    writer = TranscriptWriter(stdout, output)
    try:
        recognizer = load_recognizer(
            args.language, args.model, status=lambda msg: print(msg, file=stderr, flush=True)
        )
        device = resolve_device(list_input_devices(), args.device) if args.device else None
        with Microphone(device) as microphone:
            print("Listening... (Ctrl+C to stop)", file=stderr, flush=True)
            try:
                for chunk in microphone.chunks():
                    writer.write(recognizer.accept(chunk))
            except KeyboardInterrupt:
                pass
            writer.write(recognizer.flush())
        print("Stopped.", file=stderr, flush=True)
    finally:
        writer.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.list_devices:
            _list_devices(sys.stdout, sys.stderr)
        else:
            _listen(args, sys.stdout, sys.stderr)
    except Speech2TextError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130
    return 0
