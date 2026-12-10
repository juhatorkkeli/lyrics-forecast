import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from nextword.errors import ModelDamaged, ModelNotFound, RuntimeFailure
from nextword.model import Hyperparameters, LyricsLSTM
from nextword.text import NORMALIZATION_VERSION
from nextword.vocab import Vocabulary

FORMAT_VERSION = 1
NGRAM_FILE = "ngram.npz"  # optional comparison model, not required to load the LSTM
FILES = ("model.pt", "vocab.json", "split.json", "report.json", "report.md")


@dataclass
class LoadedModel:
    model: LyricsLSTM
    hyperparameters: Hyperparameters
    vocab: Vocabulary
    report: dict


def _write_all(
    target: Path,
    state_dict: dict,
    hp: Hyperparameters,
    vocab: Vocabulary,
    split: dict,
    report: dict,
    report_md: str,
    ngram=None,
) -> None:
    if ngram is not None:
        ngram.save(target / NGRAM_FILE)
    torch.save(
        {
            "state_dict": state_dict,
            "hyperparameters": hp.to_dict(),
            "format_version": FORMAT_VERSION,
            "normalization_version": NORMALIZATION_VERSION,
        },
        target / "model.pt",
    )
    (target / "vocab.json").write_text(json.dumps(vocab.to_json()), encoding="utf-8")
    (target / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (target / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (target / "report.md").write_text(report_md, encoding="utf-8")


def save_model_dir(
    out_dir: str,
    *,
    state_dict: dict,
    hyperparameters: Hyperparameters,
    vocab: Vocabulary,
    split: dict,
    report: dict,
    report_md: str,
    ngram=None,
) -> None:
    """Write a complete model directory, then swap it into place."""
    out = Path(out_dir)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f"{out.name}.tmp-", dir=out.parent))
    except OSError as exc:
        raise RuntimeFailure(f"cannot create '{out}': {exc.strerror}.") from exc

    try:
        _write_all(tmp, state_dict, hyperparameters, vocab, split, report, report_md, ngram)
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeFailure(
            f"not enough disk space or no permission to save the model in '{out}' ({exc.strerror}). "
            "Free some space and run again."
        ) from exc
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    old = out.with_name(f"{out.name}.old-{os.getpid()}")
    try:
        if out.exists():
            os.rename(out, old)
        try:
            os.rename(tmp, out)
        except OSError:
            if old.exists():
                os.rename(old, out)
            raise
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeFailure(f"cannot save the model in '{out}': {exc.strerror}.") from exc
    shutil.rmtree(old, ignore_errors=True)


def load_model_dir(model_dir: str) -> LoadedModel:
    directory = Path(model_dir)
    if not directory.is_dir():
        raise ModelNotFound(f"no model found in '{model_dir}'.")
    missing = [name for name in FILES if not (directory / name).is_file()]
    if missing:
        raise ModelNotFound(f"model files missing in '{model_dir}': {', '.join(missing)}.")

    try:
        checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        vocab = Vocabulary.from_json(json.loads((directory / "vocab.json").read_text("utf-8")))
        report = json.loads((directory / "report.json").read_text("utf-8"))
        json.loads((directory / "split.json").read_text("utf-8"))
        hp = Hyperparameters.from_dict(checkpoint["hyperparameters"])
        versions = (checkpoint["format_version"], checkpoint["normalization_version"])
        state_dict = checkpoint["state_dict"]
    except Exception as exc:
        raise ModelDamaged(f"a model file in '{model_dir}' cannot be read") from exc

    if versions != (FORMAT_VERSION, NORMALIZATION_VERSION):
        raise ModelDamaged(
            f"the model in '{model_dir}' was made by an incompatible version; train it again."
        )
    if vocab.size != hp.vocab_size:
        raise ModelDamaged(f"the vocabulary in '{model_dir}' does not match the model.")

    model = LyricsLSTM(hp)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ModelDamaged(f"the weights in '{model_dir}' do not match the model settings.") from exc
    model.eval()
    return LoadedModel(model, hp, vocab, report)
