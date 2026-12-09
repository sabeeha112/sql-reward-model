"""Training pairs and the cross-encoder training loop.

Loss (Bradley-Terry, as in InstructGPT's reward model):
    loss = -log sigmoid(r(question, better) - r(question, worse))

Pairs come from each question's group:
- the correct SQL against every broken variant (weight 1)
- optionally, "less bad vs. more bad" pairs between variants (weight 0.5): a query
  that runs safely but answers wrong beats one that errors, and both beat an unsafe
  one. These give the model a graded signal instead of only right/wrong.

One forward pass scores a whole question group, so every pair in it shares the work.
Large models can process a step in smaller micro-batches (micro_groups) and add up the
gradients, which gives the same update with less memory.
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .dataset import QUALITY_RANK
from .rm_eval import pairwise_accuracy, score_rows, top1_accuracy
from .scorers import RewardModel

QUALITY_PAIR_WEIGHT = 0.5


@dataclass
class Group:
    question: str
    good: str
    bads: list[str]
    qualities: list[str]


def groups(rows: Sequence[dict]) -> list[Group]:
    return [Group(r["question"], r["sql_good"], list(r["sql_bad"]), [m["quality"] for m in r["bad_meta"]])
            for r in rows]


def _quality_pairs(g: Group) -> list[tuple[int, int]]:
    return [(i, j) for i, qi in enumerate(g.qualities) for j, qj in enumerate(g.qualities)
            if QUALITY_RANK[qi] > QUALITY_RANK[qj]]


def training_pairs(rows: Sequence[dict], quality_pairs: bool = True) -> list[tuple[str, str, str, float]]:
    """(question, better_sql, worse_sql, weight), for the logistic-regression models."""
    out = []
    for g in groups(rows):
        out += [(g.question, g.good, b, 1.0) for b in g.bads]
        if quality_pairs:
            out += [(g.question, g.bads[i], g.bads[j], QUALITY_PAIR_WEIGHT) for i, j in _quality_pairs(g)]
    return out


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_cross_encoder(
    base: str,
    train_rows: Sequence[dict],
    val_rows: Sequence[dict],
    out_dir: Path,
    *,
    name: str,
    epochs: int = 10,
    lr: float = 3e-5,
    batch_groups: int = 8,
    micro_groups: int | None = None,
    gradient_checkpointing: bool = False,
    quality_pairs: bool = True,
    patience: int = 3,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> tuple[RewardModel, list[dict]]:
    import torch
    import torch.nn.functional as F

    seed_everything(seed)
    rm = RewardModel(base, name=name)
    model, device = rm.model, rm.device
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    train_groups = groups(train_rows)
    steps_per_epoch = math.ceil(len(train_groups) / batch_groups)
    total = epochs * steps_per_epoch
    warmup = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    rng = random.Random(seed)
    micro = micro_groups or batch_groups

    history, best, best_state, stale = [], (-1.0, -1.0), None, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        rng.shuffle(train_groups)
        losses = []
        for i in range(0, len(train_groups), batch_groups):
            step = train_groups[i:i + batch_groups]
            step_weight = sum(len(g.bads) + (QUALITY_PAIR_WEIGHT * len(_quality_pairs(g)) if quality_pairs else 0)
                              for g in step)
            step_loss = 0.0
            for j in range(0, len(step), micro):
                batch = step[j:j + micro]
                questions, sqls, spans = [], [], []
                for g in batch:
                    spans.append((len(sqls), g))
                    questions += [g.question] * (1 + len(g.bads))
                    sqls += [g.good, *g.bads]
                scores = rm.forward(questions, sqls)
                terms, weights = [], []
                for offset, g in spans:
                    s_good = scores[offset]
                    s_bad = scores[offset + 1: offset + 1 + len(g.bads)]
                    terms.append(-F.logsigmoid(s_good - s_bad))
                    weights.append(torch.ones(len(g.bads), device=device))
                    if quality_pairs:
                        for a, b in _quality_pairs(g):
                            terms.append(-F.logsigmoid(s_bad[a] - s_bad[b]).unsqueeze(0))
                            weights.append(torch.full((1,), QUALITY_PAIR_WEIGHT, device=device))
                t, w = torch.cat(terms), torch.cat(weights)
                # Bradley-Terry loss, plus a small penalty that keeps scores centred around zero.
                loss = (t * w).sum() / step_weight + 1e-3 * scores.pow(2).mean() * len(batch) / len(step)
                loss.backward()
                step_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(step_loss)

        scored = score_rows(val_rows, rm)
        val = (pairwise_accuracy(scored), top1_accuracy(scored))
        history.append({"epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4),
                        "val_pairwise": round(val[0], 4), "val_top1": round(val[1], 4),
                        "seconds": round(time.time() - start, 1)})
        log(f"    epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  val pairwise {val[0]:.3f}  "
            f"val top-1 {val[1]:.3f}  ({history[-1]['seconds']}s)")
        if val > best:
            best, stale = val, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                log(f"    stopping early: no validation gain for {patience} epochs")
                break

    model.load_state_dict(best_state)
    rm.save(out_dir)
    return rm, history


def free_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
