from collections import Counter
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch

from nextword.data import SongCorpus
from nextword.split import DatasetSplit
from nextword.text import BOS, SPECIALS
from nextword.vocab import UNK_ID, Vocabulary


@dataclass
class PreparedData:
    vocab: Vocabulary
    train_stream: np.ndarray  # all training songs back to back, each starting with <bos>
    validation_songs: list[np.ndarray]
    test_songs: list[np.ndarray]
    baseline_ranking: list[int]  # most frequent training words, most frequent first
    token_counts: dict  # word tokens per set
    oov_rate: float  # share of test word tokens that are out of vocabulary


def _encode(texts: list[str], vocab: Vocabulary) -> list[np.ndarray]:
    bos = vocab.index[BOS]
    return [np.array([bos, *vocab.encode(text.split())], dtype=np.int32) for text in texts]


def prepare_corpus(corpus: SongCorpus, split: DatasetSplit, vocab_size: int) -> PreparedData:
    by_id = dict(zip(corpus.ids, corpus.texts))
    train = [by_id[i] for i in split.train_ids]
    validation = [by_id[i] for i in split.validation_ids]
    test = [by_id[i] for i in split.test_ids]

    counts: Counter = Counter()
    for text in train:
        counts.update(text.split())
    vocab = Vocabulary.build(counts, vocab_size)  # training words only

    train_songs = _encode(train, vocab)
    validation_songs = _encode(validation, vocab)
    test_songs = _encode(test, vocab)

    ranking = [
        vocab.index[word]
        for word, _ in counts.most_common()
        if word not in SPECIALS and word in vocab.index
    ][:10]

    def word_tokens(songs):
        return int(sum((song >= len(SPECIALS)).sum() + (song == UNK_ID).sum() for song in songs))

    test_words = word_tokens(test_songs)
    test_unknown = int(sum((song == UNK_ID).sum() for song in test_songs))
    return PreparedData(
        vocab=vocab,
        train_stream=np.concatenate(train_songs),
        validation_songs=validation_songs,
        test_songs=test_songs,
        baseline_ranking=ranking,
        token_counts={
            "train": word_tokens(train_songs),
            "validation": word_tokens(validation_songs),
            "test": test_words,
        },
        oov_rate=test_unknown / test_words if test_words else 0.0,
    )


def training_batches(
    stream: np.ndarray, context: int, batch_size: int, rng: np.random.Generator
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Windows of `context` tokens from a random offset, shuffled, as (inputs, next-token targets)."""
    offset = int(rng.integers(0, context))
    n_windows = (len(stream) - offset - 1) // context
    usable = stream[offset : offset + n_windows * context + 1].astype(np.int64)
    inputs = usable[:-1].reshape(n_windows, context)
    targets = usable[1:].reshape(n_windows, context)
    order = rng.permutation(n_windows)
    for start in range(0, n_windows, batch_size):
        rows = order[start : start + batch_size]
        yield torch.from_numpy(inputs[rows]), torch.from_numpy(targets[rows])


def steps_per_epoch(stream_length: int, context: int, batch_size: int) -> int:
    n_windows = max((stream_length - 1) // context, 1)
    return -(-n_windows // batch_size)
