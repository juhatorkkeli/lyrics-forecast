class NextWordError(Exception):
    exit_code = 1


class UsageError(NextWordError):
    """Invalid user input (missing data, bad option, unwritable output)."""

    exit_code = 2


class RuntimeFailure(NextWordError):
    """Environment problem (disk space, CUDA, unreadable data)."""

    exit_code = 1


class ModelNotFound(NextWordError):
    """The model directory or one of its files is missing."""


class ModelDamaged(NextWordError):
    """A model file cannot be read or does not match its recorded settings."""
