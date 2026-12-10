class Speech2TextError(Exception):
    exit_code = 1


class RuntimeFailure(Speech2TextError):
    """Environment or hardware problem (no microphone, download failed)."""

    exit_code = 1


class UsageError(Speech2TextError):
    """Invalid user input (bad language, device, or output path)."""

    exit_code = 2
