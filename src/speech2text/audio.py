import queue
import re
from dataclasses import dataclass
from typing import Iterator, Optional

from speech2text.errors import RuntimeFailure, UsageError

SAMPLE_RATE = 16000
BLOCK_SIZE = 4000  # 0.25 s per chunk


@dataclass(frozen=True)
class AudioInputDevice:
    index: int
    name: str
    max_input_channels: int
    default_sample_rate: float
    is_default: bool = False


def _sounddevice():
    try:
        import sounddevice
    except OSError as exc:
        raise RuntimeFailure(
            "the PortAudio library is not installed. Install it, e.g. "
            "'sudo apt install libportaudio2'."
        ) from exc
    return sounddevice


def devices_from_query(raw_devices, default_index: Optional[int]) -> list[AudioInputDevice]:
    return [
        AudioInputDevice(
            index=i,
            name=d["name"],
            max_input_channels=d["max_input_channels"],
            default_sample_rate=d["default_samplerate"],
            is_default=(i == default_index),
        )
        for i, d in enumerate(raw_devices)
        if d["max_input_channels"] >= 1
    ]


def list_input_devices() -> list[AudioInputDevice]:
    sd = _sounddevice()
    try:
        default_index = sd.default.device[0]
        return devices_from_query(sd.query_devices(), default_index if default_index >= 0 else None)
    except sd.PortAudioError as exc:
        raise RuntimeFailure(f"cannot query audio devices ({exc}).") from exc


def resolve_device(devices: list[AudioInputDevice], selector: str) -> AudioInputDevice:
    if re.fullmatch(r"\d+", selector):
        for device in devices:
            if device.index == int(selector):
                return device
        raise UsageError(f"no input device with index {selector}. Run --list-devices.")

    matches = [d for d in devices if selector.lower() in d.name.lower()]
    if not matches:
        raise UsageError(f"no input device matches '{selector}'. Run --list-devices.")
    if len(matches) > 1:
        raise UsageError(
            f"'{selector}' matches {len(matches)} devices. Use a more specific name or an index."
        )
    return matches[0]


class Microphone:
    """Context manager yielding 16 kHz mono 16-bit PCM chunks."""

    def __init__(self, device: Optional[AudioInputDevice] = None):
        self._device = device
        self._queue: queue.Queue[bytes] = queue.Queue()
        self._stream = None

    def __enter__(self) -> "Microphone":
        sd = _sounddevice()
        if self._device is None and not list_input_devices():
            raise RuntimeFailure(
                "no input device found. Connect a microphone or run --list-devices."
            )
        try:
            self._stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                device=None if self._device is None else self._device.index,
                channels=1,
                dtype="int16",
                callback=self._on_audio,
            )
            self._stream.start()
        except sd.PortAudioError as exc:
            self._release()
            raise RuntimeFailure(
                f"cannot open the microphone ({exc}). Check that it is connected, "
                "not in use by another program, and that access is allowed."
            ) from exc
        return self

    def __exit__(self, *_exc) -> None:
        self._release()

    def _release(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _on_audio(self, indata, _frames, _time, _status) -> None:
        self._queue.put(bytes(indata))

    def chunks(self) -> Iterator[bytes]:
        while True:
            yield self._queue.get()
