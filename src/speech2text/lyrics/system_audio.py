import os
import subprocess
from typing import Callable, Optional

from speech2text.audio import AudioInputDevice
from speech2text.errors import RuntimeFailure

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

PULSE_DEVICE_NAMES = ("pulse", "pipewire", "default")


def resolve_monitor_source(run: Runner = subprocess.run) -> str:
    try:
        result = run(
            ["pactl", "get-default-sink"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except FileNotFoundError as exc:
        raise RuntimeFailure(
            "'pactl' not found. Install pulseaudio-utils to use --source system."
        ) from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeFailure(
            f"cannot find the default audio output with pactl ({exc}). "
            "Is PulseAudio or PipeWire running?"
        ) from exc
    sink = result.stdout.strip()
    if not sink:
        raise RuntimeFailure("pactl reported no default audio output.")
    return f"{sink}.monitor"


def find_pulse_device(devices: list[AudioInputDevice]) -> Optional[AudioInputDevice]:
    for wanted in PULSE_DEVICE_NAMES:
        for device in devices:
            if device.name.lower() == wanted:
                return device
    return None


def use_system_audio(
    devices: list[AudioInputDevice], run: Runner = subprocess.run
) -> Optional[AudioInputDevice]:
    """Point the sound server at the output's monitor and return the device to open."""
    os.environ["PULSE_SOURCE"] = resolve_monitor_source(run)
    return find_pulse_device(devices)
