import csv
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from nextword.errors import RuntimeFailure, UsageError
from nextword.text import NL, NORMALIZATION_VERSION, count_words, tokenize

DATA_FILE = "lyrics-data.csv"
REQUIRED_COLUMNS = ("SLink", "Lyric", "language")
MIN_WORDS = 20
NO_LANGUAGE = {"", "na", "n/a", "nan", "none"}


@dataclass(frozen=True)
class SongCorpus:
    ids: list[str]
    texts: list[str]  # normalized tokens joined by spaces, without the leading <bos>
    counts: dict


def _cache_paths(cache_dir: Path, sample: Optional[int]) -> tuple[Path, Path]:
    name = "all" if sample is None else str(sample)
    return cache_dir / f"songs-{name}.tsv", cache_dir / f"songs-{name}.json"


def _source_key(path: Path, sample: Optional[int]) -> dict:
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "normalization_version": NORMALIZATION_VERSION,
        "sample": sample,
    }


def _load_cache(cache_dir: Path, key: dict, sample: Optional[int]) -> Optional[SongCorpus]:
    tsv, meta = _cache_paths(cache_dir, sample)
    try:
        info = json.loads(meta.read_text("utf-8"))
        if info["key"] != key:
            return None
        ids, texts = [], []
        for line in tsv.read_text("utf-8").splitlines():
            song_id, text = line.split("\t", 1)
            ids.append(song_id)
            texts.append(text)
        return SongCorpus(ids, texts, info["counts"])
    except (OSError, ValueError, KeyError):
        return None


def _save_cache(cache_dir: Path, key: dict, sample: Optional[int], corpus: SongCorpus) -> None:
    tsv, meta = _cache_paths(cache_dir, sample)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tsv_tmp, meta_tmp = tsv.with_suffix(".tsv.tmp"), meta.with_suffix(".json.tmp")
        tsv_tmp.write_text(
            "".join(f"{i}\t{t}\n" for i, t in zip(corpus.ids, corpus.texts)), encoding="utf-8"
        )
        meta_tmp.write_text(json.dumps({"key": key, "counts": corpus.counts}), encoding="utf-8")
        os.replace(tsv_tmp, tsv)
        os.replace(meta_tmp, meta)
    except OSError:
        pass  # the cache is only an optimization


def read_songs(
    data_dir: str,
    sample: Optional[int] = None,
    cache_dir: Optional[str] = None,
    progress: Optional[Callable[[int], None]] = None,
) -> SongCorpus:
    path = Path(data_dir) / DATA_FILE
    if not path.is_file():
        raise UsageError(
            f"cannot find '{path}'. Use --data-dir to point to the folder with the lyrics file."
        )

    cache = Path(cache_dir) if cache_dir else None
    key = _source_key(path, sample)
    if cache is not None:
        cached = _load_cache(cache, key, sample)
        if cached is not None:
            return cached

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    skipped = {"not_english": 0, "no_language": 0, "too_short": 0, "duplicate": 0}
    ids: list[str] = []
    texts: list[str] = []
    seen_hashes: set[bytes] = set()
    seen_ids: set[str] = set()
    rows_read = english = 0

    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise UsageError(
                    f"'{path}' lacks the columns {', '.join(missing)}. It must have "
                    f"{', '.join(REQUIRED_COLUMNS)}."
                )
            for row in reader:
                rows_read += 1
                if progress is not None and rows_read % 20000 == 0:
                    progress(rows_read)
                language = (row["language"] or "").strip().lower()
                if language != "en":
                    skipped["no_language" if language in NO_LANGUAGE else "not_english"] += 1
                    continue
                english += 1

                tokens = tokenize(row["Lyric"] or "")[1:]
                if count_words(tokens) < MIN_WORDS:
                    skipped["too_short"] += 1
                    continue
                digest = hashlib.blake2b(
                    " ".join(t for t in tokens if t != NL).encode(), digest_size=16
                ).digest()
                if digest in seen_hashes:
                    skipped["duplicate"] += 1
                    continue
                seen_hashes.add(digest)

                song_id = (row["SLink"] or "").replace("\t", " ").replace("\n", " ").strip()
                if not song_id or song_id in seen_ids:
                    song_id = f"{song_id or 'row'}#{rows_read}"
                seen_ids.add(song_id)
                ids.append(song_id)
                texts.append(" ".join(tokens))
                if sample is not None and len(ids) >= sample:
                    break
    except UnicodeDecodeError as exc:
        raise RuntimeFailure(f"cannot read '{path}' as UTF-8 text ({exc.reason}).") from exc
    except csv.Error as exc:
        raise RuntimeFailure(f"cannot parse '{path}' ({exc}).") from exc
    except OSError as exc:
        raise RuntimeFailure(f"cannot read '{path}': {exc.strerror}.") from exc

    counts = {"rows_read": rows_read, "english": english, "skipped": skipped}
    corpus = SongCorpus(ids, texts, counts)
    if cache is not None:
        _save_cache(cache, key, sample, corpus)
    return corpus
