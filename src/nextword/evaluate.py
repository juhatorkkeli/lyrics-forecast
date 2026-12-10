import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from nextword.text import SPECIALS
from nextword.vocab import PAD_ID, UNK_ID

N_SPECIALS = len(SPECIALS)
EVAL_BATCH = 64


@dataclass
class Metrics:
    top1: float
    top5: float
    perplexity: Optional[float]
    positions: int
    unknown_targets: int

    def to_dict(self) -> dict:
        return {
            "top1": self.top1,
            "top5": self.top5,
            "perplexity": self.perplexity,
            "positions": self.positions,
            "unknown_targets": self.unknown_targets,
        }


def build_windows(songs: list[np.ndarray], context: int):
    """Windows of `context` tokens with half overlap; each position is scored in exactly one window.

    Scored positions have at least context/2 tokens of history (or start at the song start).
    Returns (inputs, targets, scored) as arrays of shape (windows, context); padding uses id 0.
    """
    stride = max(context // 2, 1)
    first_new = context - stride
    inputs, targets, scored = [], [], []
    for song in songs:
        inp, tgt = song[:-1], song[1:]
        n = len(inp)
        start = 0
        while n > 0:
            end = min(start + context, n)
            width = end - start
            x = np.zeros(context, dtype=np.int64)
            y = np.zeros(context, dtype=np.int64)
            m = np.zeros(context, dtype=bool)
            x[:width], y[:width] = inp[start:end], tgt[start:end]
            m[first_new if start > 0 else 0 : width] = True
            inputs.append(x)
            targets.append(y)
            scored.append(m)
            if start + context >= n:
                break
            start += stride
    if not inputs:
        empty = np.zeros((0, context), dtype=np.int64)
        return empty, empty, empty.astype(bool)
    return np.stack(inputs), np.stack(targets), np.stack(scored)


def topk_hits(logits: torch.Tensor, targets: torch.Tensor):
    """Boolean tensors: target is the top-1 / within the top-5 among real words."""
    masked = logits.float().clone()
    masked[:, :N_SPECIALS] = float("-inf")
    top = masked.topk(5, dim=1).indices
    return top[:, 0] == targets, (top == targets.unsqueeze(1)).any(dim=1)


@torch.no_grad()
def evaluate_model(model, songs: list[np.ndarray], context: int, device: str) -> Metrics:
    inputs, targets, scored = build_windows(songs, context)
    word_mask = scored & (targets >= N_SPECIALS)
    unknown = int((scored & (targets == UNK_ID)).sum())
    positions = int(word_mask.sum())
    if positions == 0:
        return Metrics(0.0, 0.0, None, 0, unknown)

    was_training = model.training
    model.eval()
    hits1 = hits5 = 0
    nll, n = 0.0, 0
    for start in range(0, len(inputs), EVAL_BATCH):
        x = torch.from_numpy(inputs[start : start + EVAL_BATCH]).to(device)
        y = torch.from_numpy(targets[start : start + EVAL_BATCH]).to(device)
        mask = torch.from_numpy(word_mask[start : start + EVAL_BATCH]).to(device)
        if not bool(mask.any()):
            continue
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, _ = model(x)
        logits, y = logits[mask].float(), y[mask]
        nll += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        top1, top5 = topk_hits(logits, y)
        hits1 += int(top1.sum())
        hits5 += int(top5.sum())
    if was_training:
        model.train()
    return Metrics(hits1 / n, hits5 / n, math.exp(nll / n), positions, unknown)


def evaluate_baseline(songs: list[np.ndarray], ranking: list[int], context: int) -> Metrics:
    """Always suggests the most frequent training words, scored on the same positions."""
    _, targets, scored = build_windows(songs, context)
    word_mask = scored & (targets >= N_SPECIALS)
    chosen = targets[word_mask]
    positions = len(chosen)
    unknown = int((scored & (targets == UNK_ID)).sum())
    if positions == 0:
        return Metrics(0.0, 0.0, None, 0, unknown)
    top1 = float((chosen == ranking[0]).mean())
    top5 = float(np.isin(chosen, ranking[:5]).mean())
    return Metrics(top1, top5, None, positions, unknown)
