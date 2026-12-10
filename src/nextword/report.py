from datetime import datetime, timezone
from typing import Optional

from nextword.artifacts import FORMAT_VERSION
from nextword.evaluate import Metrics


def _check_metrics(name: str, metrics: dict) -> None:
    top1, top5 = metrics["top1"], metrics["top5"]
    if not (0.0 <= top1 <= 1.0 and 0.0 <= top5 <= 1.0 and top5 >= top1):
        raise ValueError(f"{name}: accuracy values must be fractions with top5 >= top1")


def build_report(
    *,
    settings: dict,
    data_counts: dict,
    model: dict[str, Metrics],
    baseline: dict[str, Metrics],
    training: dict,
    ngram: Optional[dict] = None,
) -> dict:
    model_metrics = {part: m.to_dict() for part, m in model.items()}
    baseline_metrics = {
        part: {"top1": m.top1, "top5": m.top5, "positions": m.positions}
        for part, m in baseline.items()
    }
    for part in model_metrics:
        _check_metrics(f"model {part}", model_metrics[part])
        _check_metrics(f"baseline {part}", baseline_metrics[part])
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "format_version": FORMAT_VERSION,
        "settings": settings,
        "data_counts": data_counts,
        "model_metrics": model_metrics,
        "baseline_metrics": baseline_metrics,
        "training": training,
    }
    if ngram is not None:
        add_ngram(report, ngram["metrics"], ngram["stats"])
    return report


def add_ngram(report: dict, metrics: dict[str, Metrics], stats: dict) -> None:
    """Attach the n-gram comparison model's results to a report."""
    ngram_metrics = {part: m.to_dict() for part, m in metrics.items()}
    for part, values in ngram_metrics.items():
        _check_metrics(f"n-gram {part}", values)
    report["ngram_metrics"] = ngram_metrics
    report["ngram"] = stats


def _pct(value: float) -> str:
    return f"{value:.1%}"


def render_markdown(report: dict) -> str:
    counts, training, settings = report["data_counts"], report["training"], report["settings"]
    skipped = counts["skipped"]
    lines = [
        "# Next-word model report",
        "",
        f"Created: {report['created_at']}",
        "",
        "## Data",
        "",
        f"- Songs: train {counts['songs']['train']}, validation {counts['songs']['validation']}, "
        f"test {counts['songs']['test']}",
        f"- Word tokens: train {counts['tokens']['train']}, validation {counts['tokens']['validation']}, "
        f"test {counts['tokens']['test']}",
        f"- Skipped: not English {skipped['not_english']}, no language label {skipped['no_language']}, "
        f"too short {skipped['too_short']}, duplicates {skipped['duplicate']}",
        f"- Out-of-vocabulary rate (test): {_pct(counts['oov_rate'])}",
        "",
        "## Accuracy on songs not used for training",
        "",
        "| Set | Model top-1 | Model top-5 | Baseline top-1 | Baseline top-5 | Perplexity | Positions |",
        "|-----|-------------|-------------|----------------|----------------|------------|-----------|",
    ]
    for part in ("validation", "test"):
        m, b = report["model_metrics"][part], report["baseline_metrics"][part]
        perplexity = f"{m['perplexity']:.1f}" if m["perplexity"] else "n/a"
        lines.append(
            f"| {part} | {_pct(m['top1'])} | {_pct(m['top5'])} | {_pct(b['top1'])} | "
            f"{_pct(b['top5'])} | {perplexity} | {m['positions']} |"
        )
    lines += ["", "The baseline always suggests the most frequent training words.", ""]
    if "ngram_metrics" in report:
        lines += _ngram_section(report)
    lines += [
        "## Training",
        "",
        f"- Epochs completed: {settings['epochs_run']}, stopped because: {training['stop_reason']}",
        f"- Duration: {training['duration_seconds'] / 60:.1f} minutes on {settings['device']}",
        f"- Best validation loss: {training['best_validation_loss']:.3f}",
        f"- Seed: {settings['seed']}, sample: {settings['sample'] or 'all songs'}",
        f"- Hyperparameters: {settings['hyperparameters']}",
        "",
    ]
    return "\n".join(lines)


def _duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "n/a"
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


def _ngram_section(report: dict) -> list[str]:
    stats = report["ngram"]
    rows = [
        ("Most-frequent-words baseline", report["baseline_metrics"], None),
        (f"{stats['order']}-gram (Kneser-Ney)", report["ngram_metrics"], stats["train_seconds"]),
        ("LSTM", report["model_metrics"], report["training"]["duration_seconds"]),
    ]
    lines = [
        "## Method comparison",
        "",
        "All methods are scored on the same positions of songs not used for training.",
        "",
        "| Method | Set | Top-1 | Top-5 | Perplexity | Training time |",
        "|--------|-----|-------|-------|------------|---------------|",
    ]
    for name, metrics, seconds in rows:
        for part in ("validation", "test"):
            m = metrics[part]
            perplexity = f"{m['perplexity']:.1f}" if m.get("perplexity") else "n/a"
            duration = _duration(seconds)
            lines.append(
                f"| {name} | {part} | {_pct(m['top1'])} | {_pct(m['top5'])} | {perplexity} | {duration} |"
            )
    lines += [
        "",
        f"{stats['order']}-gram model: {stats['ngrams_stored']} of {stats['ngrams_total']} "
        f"{stats['order']}-grams kept (count at least {stats['min_count']}), "
        f"{stats['size_mb']:.0f} MB uncompressed.",
        "",
    ]
    return lines
