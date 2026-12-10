"""N-gram language model with interpolated Kneser-Ney smoothing, the comparison method for the LSTM."""

import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from nextword.evaluate import Metrics, build_windows
from nextword.text import SPECIALS
from nextword.vocab import BOS_ID, UNK_ID

N_SPECIALS = len(SPECIALS)
DEFAULT_ORDER = 4
DEFAULT_MIN_COUNT = 1
CANDIDATES_PER_LEVEL = 64  # successors considered per level when ranking suggestions


def _discount(counts: np.ndarray) -> float:
    """Ney's estimate n1 / (n1 + 2 n2) from the count-of-counts."""
    n1, n2 = int((counts == 1).sum()), int((counts == 2).sum())
    if n1 + 2 * n2 == 0:
        return 0.75
    return min(max(n1 / (n1 + 2 * n2), 0.1), 0.95)


class NGramModel:
    """Each level adds A + g * (lower level), where A is the discounted count share and g the freed mass.

    The highest level uses real counts; the lower levels use continuation counts (the number of
    distinct words that precede), which is what makes Kneser-Ney better than plain backoff.
    `levels[i]` holds the sorted keys and counts of the (i + 2)-grams; a key packs the words in base V.
    """

    def __init__(self, vocab_size, discounts, levels, cont1, stats=None):
        self.vocab_size = int(vocab_size)
        self.order = len(levels) + 1
        self.discounts = tuple(float(d) for d in discounts)  # (d1, d2, ..., d_order)
        self.levels = [(keys, counts) for keys, counts in levels]
        self.cont1 = cont1  # per word: distinct left neighbours
        self.stats = dict(stats or {})
        self._derive()

    def _derive(self) -> None:
        V = self.vocab_size
        self._contexts = []  # per level: sorted context keys, total count, number of distinct words
        for keys, counts in self.levels:
            ctx = keys // V
            ctx_keys, starts = np.unique(ctx, return_index=True)
            total = np.add.reduceat(counts.astype(np.int64), starts) if len(starts) else starts
            self._contexts.append((ctx_keys, total, np.diff(np.append(starts, len(ctx)))))
        d1 = self.discounts[0]
        tot1 = float(self.cont1.sum())
        n1 = int((self.cont1 > 0).sum())
        self._p1 = np.maximum(self.cont1 - d1, 0.0) / tot1 + d1 * n1 / tot1 / V
        order = np.argsort(-self._p1, kind="stable")
        self._order1 = order[order >= N_SPECIALS]

    @classmethod
    def fit(
        cls,
        stream: np.ndarray,
        vocab_size: int,
        order: int = DEFAULT_ORDER,
        min_count: int = DEFAULT_MIN_COUNT,
    ) -> "NGramModel":
        """Train on songs stored back to back, each starting with <bos>."""
        started = time.monotonic()
        V, n = int(vocab_size), int(order)
        if n < 2 or V**n >= 2**62:
            raise ValueError("order must be at least 2 and small enough for the vocabulary size")
        stream = stream.astype(np.int64)
        # Extra <bos> tokens give a song's first word a full context.
        starts = np.flatnonzero(stream == BOS_ID)
        padded = np.insert(stream, np.repeat(starts, n - 2), BOS_ID)
        length = len(padded) - n + 1
        keep = padded[n - 1 : n - 1 + length] != BOS_ID  # also drops n-grams that span two songs
        key = np.zeros(int(keep.sum()), dtype=np.int64)
        for shift in range(n):
            key = key * V + padded[shift : shift + length][keep]
        keys, counts = np.unique(key, return_counts=True)
        del key, padded

        total = len(keys)
        discounts = {n: _discount(counts)}
        kept = counts >= min_count
        levels = {n: (keys[kept], counts[kept].astype(np.int32))}
        for k in range(n - 1, 1, -1):  # continuation counts from the unpruned higher level
            keys, counts = np.unique(keys % V**k, return_counts=True)
            discounts[k] = _discount(counts)
            levels[k] = (keys, counts.astype(np.int32))
        cont1 = np.bincount(keys % V, minlength=V).astype(np.float64)
        discounts[1] = _discount(cont1[cont1 > 0])

        model = cls(
            V,
            [discounts[k] for k in range(1, n + 1)],
            [levels[k] for k in range(2, n + 1)],
            cont1,
        )
        model.stats = {
            "order": n,
            "min_count": min_count,
            "ngrams_total": int(total),
            "ngrams_stored": int(kept.sum()),
            "train_seconds": time.monotonic() - started,
            "size_mb": model.nbytes / 1e6,
        }
        return model

    @property
    def nbytes(self) -> int:
        arrays = [self.cont1] + [a for level in self.levels for a in level]
        return int(sum(a.nbytes for a in arrays))

    def _pack(self, context: np.ndarray, size: int) -> np.ndarray:
        key = np.zeros(len(context), dtype=np.int64)
        for column in range(context.shape[1] - size, context.shape[1]):
            key = key * self.vocab_size + context[:, column]
        return key

    def prob(self, context: np.ndarray, w: np.ndarray) -> np.ndarray:
        """P(w | previous words) for an (n, order - 1) int64 array of contexts (oldest word first)."""
        V = self.vocab_size
        p = self._p1[w]
        for index, (keys, counts) in enumerate(self.levels):
            k = index + 2
            d = self.discounts[k - 1]
            ctx = self._pack(context, k - 1)
            ctx_keys, ctx_total, ctx_n = self._contexts[index]
            if len(ctx_keys):
                at = np.minimum(np.searchsorted(ctx_keys, ctx), len(ctx_keys) - 1)
                found = ctx_keys[at] == ctx
                total = np.where(found, ctx_total[at], 0)
                distinct = np.where(found, ctx_n[at], 0)
            else:
                total = distinct = np.zeros(len(ctx))
            count = self._lookup(keys, counts, ctx * V + w)
            safe = np.where(total > 0, total, 1.0)
            p = np.where(total > 0, np.maximum(count - d, 0.0) / safe + d * distinct / safe * p, p)
        return p

    @staticmethod
    def _lookup(keys: np.ndarray, counts: np.ndarray, wanted: np.ndarray) -> np.ndarray:
        if len(keys) == 0:
            return np.zeros(len(wanted))
        at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        return np.where(keys[at] == wanted, counts[at], 0).astype(np.float64)

    def top_k(self, history: Sequence[int], k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """The k most likely real words after the last `order - 1` words, with their probabilities."""
        V = self.vocab_size
        row = np.array(history, dtype=np.int64)[None, :]
        seen = []
        for index, (keys, counts) in enumerate(self.levels):
            ctx = int(self._pack(row, index + 1)[0])
            lo, hi = np.searchsorted(keys, [ctx * V, (ctx + 1) * V])
            words = keys[lo:hi] % V
            if len(words) > CANDIDATES_PER_LEVEL:  # a long list only matters through its most frequent words
                words = words[np.argpartition(-counts[lo:hi], CANDIDATES_PER_LEVEL)[:CANDIDATES_PER_LEVEL]]
            seen.append(words)
        # Words outside every list rank by unigram probability, so the next few of those are enough.
        filler = self._order1[: k + sum(len(s) for s in seen)]
        candidates = np.unique(np.concatenate([*seen, filler]))
        candidates = candidates[candidates >= N_SPECIALS]
        probs = self.prob(np.repeat(row, len(candidates), axis=0), candidates)
        best = np.argsort(-probs, kind="stable")[:k]
        return candidates[best], probs[best]

    def suggest(self, context_ids: list[int], k: int = 5) -> list[tuple[int, float]]:
        """Ranked (word id, probability) for the word after the given ids."""
        history = ([BOS_ID] * (self.order - 1) + list(context_ids))[-(self.order - 1) :]
        ids, probs = self.top_k(history, k)
        return list(zip(ids.tolist(), probs.tolist()))

    def save(self, path: Path) -> None:
        arrays = {"vocab_size": np.array(self.vocab_size), "discounts": np.array(self.discounts)}
        arrays["cont1"] = self.cont1
        for index, (keys, counts) in enumerate(self.levels):
            arrays[f"keys{index + 2}"], arrays[f"counts{index + 2}"] = keys, counts
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "NGramModel":
        with np.load(path, allow_pickle=False) as data:
            discounts = data["discounts"]
            levels = [(data[f"keys{k}"], data[f"counts{k}"]) for k in range(2, len(discounts) + 1)]
            return cls(int(data["vocab_size"]), discounts, levels, data["cont1"])


def evaluate_ngram(model: NGramModel, songs: list[np.ndarray], context: int) -> Metrics:
    """Score the same positions as `evaluate_model` so the numbers are directly comparable."""
    inputs, targets, scored = build_windows(songs, context)
    word_mask = scored & (targets >= N_SPECIALS)
    unknown = int((scored & (targets == UNK_ID)).sum())
    positions = int(word_mask.sum())
    if positions == 0:
        return Metrics(0.0, 0.0, None, 0, unknown)

    width = model.order - 1
    padded = np.concatenate([np.full((len(inputs), width - 1), BOS_ID, dtype=np.int64), inputs], axis=1)
    columns = [padded[:, shift : shift + inputs.shape[1]][word_mask] for shift in range(width)]
    history = np.stack(columns, axis=1)  # previous words ending with the current one
    w = targets[word_mask]
    perplexity = math.exp(-float(np.log(model.prob(history, w)).mean()))

    contexts, first, inverse = np.unique(model._pack(history, width), return_index=True, return_inverse=True)
    top = np.full((len(contexts), 5), -1, dtype=np.int64)
    for row, at in enumerate(first):
        ids, _ = model.top_k(history[at], 5)
        top[row, : len(ids)] = ids
    ranked = top[inverse]
    return Metrics(
        float((ranked[:, 0] == w).mean()),
        float((ranked == w[:, None]).any(axis=1).mean()),
        perplexity,
        positions,
        unknown,
    )
