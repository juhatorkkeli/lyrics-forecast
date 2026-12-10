import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import torch

from nextword.artifacts import save_model_dir
from nextword.corpus import prepare_corpus
from nextword.data import read_songs
from nextword.errors import NextWordError, RuntimeFailure, UsageError
from nextword.evaluate import evaluate_baseline, evaluate_model
from nextword.ngram import DEFAULT_MIN_COUNT, DEFAULT_ORDER, NGramModel, evaluate_ngram
from nextword.model import Hyperparameters, LyricsLSTM
from nextword.report import build_report, render_markdown
from nextword.split import make_split
from nextword.train import LEARNING_RATE, train_model
from nextword.vocab import DEFAULT_SIZE

MIN_SONGS = 50
MIN_VOCAB = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nextword-train",
        description="Train and validate a next-word model on the English songs.",
    )
    parser.add_argument("--data-dir", default="data-original", help="folder with lyrics-data.csv")
    parser.add_argument("--out", default="models/next_word", help="where to save the model")
    parser.add_argument("--sample", type=int, help="use only the first N unique English songs")
    parser.add_argument("--seed", type=int, default=42, help="seed for the song split")
    parser.add_argument("--epochs", type=int, default=10, help="maximum number of epochs")
    parser.add_argument("--time-limit", type=float, default=90.0, help="stop after this many minutes")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="peak learning rate")
    parser.add_argument("--dropout", type=float, default=Hyperparameters.dropout)
    parser.add_argument("--hidden", type=int, default=Hyperparameters.hidden, help="LSTM units per layer")
    parser.add_argument("--ngram-order", type=int, default=DEFAULT_ORDER, help="order of the n-gram comparison model")
    parser.add_argument("--ngram-min-count", type=int, default=DEFAULT_MIN_COUNT, help="drop rarer n-grams")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def _validate(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise UsageError("--epochs must be at least 1.")
    if args.time_limit <= 0:
        raise UsageError("--time-limit must be greater than 0 minutes.")
    if args.sample is not None and args.sample < 1:
        raise UsageError("--sample must be at least 1.")
    if not 0.0 <= args.dropout < 1.0:
        raise UsageError("--dropout must be at least 0 and below 1.")
    if args.hidden < 1 or args.learning_rate <= 0:
        raise UsageError("--hidden and --learning-rate must be positive.")
    if not 2 <= args.ngram_order <= 4 or args.ngram_min_count < 1:
        raise UsageError("--ngram-order must be 2 to 4 and --ngram-min-count at least 1.")
    if args.vocab_size < MIN_VOCAB:
        raise UsageError(f"--vocab-size must be at least {MIN_VOCAB}.")


def _check_out_writable(out: str) -> None:
    path = Path(out).absolute()
    existing = path
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir() or not os.access(existing, os.W_OK):
        raise UsageError(f"cannot write to '{out}': '{existing}' is not a writable folder.")


def _resolve_device(choice: str) -> str:
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeFailure("CUDA is not available. Use --device cpu or auto.")
    return choice


def _percent(value: float) -> str:
    return f"{value:.1%}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    def status(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    try:
        _validate(args)
        _check_out_writable(args.out)

        status("Reading songs...")
        cache_dir = os.environ.get("NEXTWORD_CACHE_DIR", "data/processed")
        corpus = read_songs(
            args.data_dir,
            args.sample,
            cache_dir,
            progress=lambda rows: status(f"Reading songs... {rows} rows"),
        )
        if len(corpus.ids) < MIN_SONGS:
            raise UsageError(
                f"only {len(corpus.ids)} English songs found; need at least {MIN_SONGS} to train. "
                "Check --data-dir or --sample."
            )

        status("Preparing...")
        split = make_split(corpus.ids, args.seed)
        data = prepare_corpus(corpus, split, args.vocab_size)
        hp = Hyperparameters(vocab_size=data.vocab.size, hidden=args.hidden, dropout=args.dropout)
        if len(data.train_stream) <= hp.context:
            raise UsageError("the training songs are too short to train on.")

        device = _resolve_device(args.device)
        model = LyricsLSTM(hp)
        status(f"Training on {device}...")
        result = train_model(
            model,
            data,
            epochs=args.epochs,
            time_limit_minutes=args.time_limit,
            device=device,
            seed=args.seed,
            peak_lr=args.learning_rate,
            progress=status,
        )

        status("Evaluating...")
        sets = {"validation": data.validation_songs, "test": data.test_songs}
        model_metrics = {n: evaluate_model(model, songs, hp.context, device) for n, songs in sets.items()}
        baseline = {n: evaluate_baseline(songs, data.baseline_ranking, hp.context) for n, songs in sets.items()}

        status("Training the n-gram comparison model...")
        ngram = NGramModel.fit(data.train_stream, data.vocab.size, args.ngram_order, args.ngram_min_count)
        ngram_metrics = {n: evaluate_ngram(ngram, songs, hp.context) for n, songs in sets.items()}

        counts = dict(corpus.counts)
        counts.update(
            songs=split.counts,
            tokens=data.token_counts,
            oov_rate=data.oov_rate,
        )
        report = build_report(
            settings={
                "seed": args.seed,
                "epochs_run": result.epochs_run,
                "time_limit_minutes": args.time_limit,
                "device": device,
                "learning_rate": args.learning_rate,
                "sample": args.sample,
                "hyperparameters": hp.to_dict(),
            },
            data_counts=counts,
            model=model_metrics,
            baseline=baseline,
            training={
                "duration_seconds": result.duration_seconds,
                "best_validation_loss": result.best_validation_loss,
                "stop_reason": result.stop_reason,
            },
            ngram={"metrics": ngram_metrics, "stats": ngram.stats},
        )

        status("Saving...")
        save_model_dir(
            args.out,
            state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            hyperparameters=hp,
            vocab=data.vocab,
            split=split.to_json(),
            report=report,
            report_md=render_markdown(report),
            ngram=ngram,
        )
    except NextWordError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("error: interrupted. Any previously saved model is unchanged.", file=sys.stderr)
        return 1

    skipped = corpus.counts["skipped"]
    print(
        f"Songs used: {len(corpus.ids)} (train {split.counts['train']}, "
        f"validation {split.counts['validation']}, test {split.counts['test']})\n"
        f"Skipped: not English {skipped['not_english']}, no language label {skipped['no_language']}, "
        f"too short {skipped['too_short']}, duplicates {skipped['duplicate']}\n"
        f"Vocabulary: {data.vocab.size} words, out-of-vocabulary rate {_percent(data.oov_rate)}"
    )
    for name in ("validation", "test"):
        m, b, g = model_metrics[name], baseline[name], ngram_metrics[name]
        print(
            f"{name.capitalize():<10} model top-1 {_percent(m.top1)}  top-5 {_percent(m.top5)}  |  "
            f"n-gram top-1 {_percent(g.top1)}  top-5 {_percent(g.top5)}  |  "
            f"most-frequent-words baseline top-1 {_percent(b.top1)}  top-5 {_percent(b.top5)}"
        )
    print(
        f"Training: {result.epochs_run} epochs completed in {result.duration_seconds / 60:.1f} min "
        f"on {device} (stopped: {result.stop_reason})\nSaved to {args.out}"
    )
    return 0
