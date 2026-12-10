import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from nextword.artifacts import NGRAM_FILE
from nextword.corpus import prepare_corpus
from nextword.data import read_songs
from nextword.errors import ModelNotFound, NextWordError, UsageError
from nextword.evaluate import evaluate_baseline
from nextword.ngram import DEFAULT_MIN_COUNT, DEFAULT_ORDER, NGramModel, evaluate_ngram
from nextword.report import add_ngram, render_markdown
from nextword.split import make_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nextword-ngram",
        description="Train the n-gram comparison model and add its results to an existing model report.",
    )
    parser.add_argument("--data-dir", default="data-original", help="folder with lyrics-data.csv")
    parser.add_argument("--model-dir", default="models/next_word", help="folder with a trained model")
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER, help="n-gram order (2 to 4)")
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT, help="drop rarer trigrams")
    return parser


def _replace_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    def status(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    try:
        if args.min_count < 1 or not 2 <= args.order <= 4:
            raise UsageError("--min-count must be at least 1 and --order 2 to 4.")
        model_dir = Path(args.model_dir)
        report_path = model_dir / "report.json"
        if not report_path.is_file():
            raise ModelNotFound(f"no trained model report found in '{model_dir}'. Run nextword-train first.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        settings = report["settings"]

        status("Reading songs...")
        corpus = read_songs(
            args.data_dir,
            settings["sample"],
            os.environ.get("NEXTWORD_CACHE_DIR", "data/processed"),
            progress=lambda rows: status(f"Reading songs... {rows} rows"),
        )
        split = make_split(corpus.ids, settings["seed"])
        data = prepare_corpus(corpus, split, settings["hyperparameters"]["vocab_size"])
        counts = report["data_counts"]
        if split.counts != counts["songs"] or data.token_counts != counts["tokens"]:
            raise UsageError(
                "the data does not match the data the model was trained on, so the results would not be "
                "comparable. Use the same --data-dir, or train the model again."
            )

        context = settings["hyperparameters"]["context"]
        status("Training the n-gram model...")
        ngram = NGramModel.fit(data.train_stream, data.vocab.size, args.order, args.min_count)
        status("Evaluating...")
        sets = {"validation": data.validation_songs, "test": data.test_songs}
        metrics = {name: evaluate_ngram(ngram, songs, context) for name, songs in sets.items()}

        # The saved baseline figures must come from the same positions; fail loudly if they do not.
        for name, songs in sets.items():
            positions = evaluate_baseline(songs, data.baseline_ranking, context).positions
            if positions != report["baseline_metrics"][name]["positions"] or positions != metrics[name].positions:
                raise UsageError("the evaluated positions differ from the saved report; train again.")

        add_ngram(report, metrics, ngram.stats)
        ngram.save(model_dir / NGRAM_FILE)
        _replace_text(report_path, json.dumps(report, indent=2))
        _replace_text(model_dir / "report.md", render_markdown(report))
    except NextWordError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("error: interrupted. The saved report is unchanged.", file=sys.stderr)
        return 1

    for name, m in metrics.items():
        print(f"{name.capitalize():<10} n-gram top-1 {m.top1:.1%}  top-5 {m.top5:.1%}  perplexity {m.perplexity:.1f}")
    print(f"Updated {model_dir / 'report.md'}")
    return 0
