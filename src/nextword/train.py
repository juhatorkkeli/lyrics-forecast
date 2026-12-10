import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from nextword.corpus import PreparedData, steps_per_epoch, training_batches
from nextword.evaluate import evaluate_model

BATCH_SIZE = 64
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
WARMUP_STEPS = 200
PATIENCE = 2  # epochs without validation improvement before stopping
HEARTBEAT_SECONDS = 60
RATE_START, RATE_END = 20, 120  # steps used to measure speed once the GPU is warm


@dataclass
class TrainingResult:
    best_state: dict
    best_validation_loss: float
    epochs_run: int
    stop_reason: str
    duration_seconds: float


def _cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_model(
    model,
    data: PreparedData,
    *,
    epochs: int,
    time_limit_minutes: float,
    device: str,
    seed: int,
    peak_lr: float | None = None,
    progress: Callable[[str], None] = lambda _msg: None,
) -> TrainingResult:
    peak_lr = LEARNING_RATE if peak_lr is None else peak_lr
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    context = model.hp.context
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=WEIGHT_DECAY)
    per_epoch = steps_per_epoch(len(data.train_stream), context, BATCH_SIZE)
    total_steps = per_epoch * epochs
    planned = {"total": total_steps}  # shrinks if the time limit allows fewer steps

    def learning_rate(step: int) -> float:
        warm = min(1.0, (step + 1) / WARMUP_STEPS)
        return peak_lr * warm * 0.5 * (1 + math.cos(math.pi * min(step / planned["total"], 1.0)))

    start = time.monotonic()
    deadline = start + time_limit_minutes * 60
    best_loss, best_state = float("inf"), None
    stale, step, epochs_run = 0, 0, 0
    stop_reason = "epoch_limit"
    last_report = start

    def validate():
        metrics = evaluate_model(model, data.validation_songs, context, device)
        loss = math.log(metrics.perplexity) if metrics.perplexity else float("inf")
        return loss, metrics

    for epoch in range(1, epochs + 1):
        model.train()
        running = torch.zeros((), device=device)
        batches = 0
        timed_out = False
        for x, y in training_batches(data.train_stream, context, BATCH_SIZE, rng):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            running += loss.detach()
            batches += 1
            step += 1

            now = time.monotonic()
            if step == RATE_START:
                rate_start = now
            elif step == RATE_END:
                # Leave ~10% of the remaining time for validation passes.
                affordable = int((RATE_END - RATE_START) / (now - rate_start) * (deadline - now) * 0.9)
                planned["total"] = max(min(total_steps, step + affordable), step + 1)
            if now - last_report >= HEARTBEAT_SECONDS:
                last_report = now
                progress(
                    f"Epoch {epoch}/{epochs}  step {batches}/{per_epoch}  "
                    f"loss {running.item() / batches:.2f}  elapsed {(now - start) / 60:.0f}m"
                )
            if now > deadline or (step >= planned["total"] and planned["total"] < total_steps):
                timed_out = True
                break

        val_loss, metrics = validate()
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, _cpu_state(model), 0
        else:
            stale += 1
        epochs_run = epoch if not timed_out else epoch - 1
        elapsed = time.monotonic() - start
        progress(
            f"Epoch {epoch}/{epochs}  loss {running.item() / max(batches, 1):.2f}  "
            f"val loss {val_loss:.2f}  val top-5 {metrics.top5:.1%}  elapsed {elapsed / 60:.1f}m"
        )
        if timed_out:
            stop_reason = "time_limit"
            break
        if elapsed > time_limit_minutes * 60:
            stop_reason = "time_limit"
            break
        if stale >= PATIENCE:
            stop_reason = "no_improvement"
            break

    if best_state is None:
        best_state = _cpu_state(model)
    model.load_state_dict(best_state)
    return TrainingResult(
        best_state=best_state,
        best_validation_loss=best_loss,
        epochs_run=epochs_run,
        stop_reason=stop_reason,
        duration_seconds=time.monotonic() - start,
    )
