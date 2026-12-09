"""Everything that can score (question, SQL) pairs: baselines and both reward models.

A scorer maps (question, [sql, ...]) to one float per SQL, higher meaning better.
Pairwise preference comes from comparing scores, Bradley-Terry style:
P(a beats b) = sigmoid(score_a - score_b).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np

from .features import FEATURE_NAMES, vector
from .guardrails import canonicalize, inspect

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_BASE = "cross-encoder/ms-marco-MiniLM-L6-v2"
MAX_LEN = 256


class Scorer(Protocol):
    name: str

    def score(self, question: str, sqls: Sequence[str]) -> list[float]: ...


def compare(scorer: Scorer, question: str, sql_a: str, sql_b: str) -> float:
    """The assignment's interface: probability that sql_a is the better query."""
    a, b = scorer.score(question, [sql_a, sql_b])
    return 1 / (1 + math.exp(-(a - b)))


class FunctionScorer:
    def __init__(self, name: str, fn: Callable[[str, str], float]):
        self.name, self.fn = name, fn

    def score(self, question, sqls):
        return [float(self.fn(question, s)) for s in sqls]


def baselines() -> list[FunctionScorer]:
    def rules(question, sql):
        return -float(len(set(inspect(sql, question).flags)))

    return [
        FunctionScorer("random (ties)", lambda q, s: 0.0),
        FunctionScorer("prefer longer SQL", lambda q, s: len(s)),
        FunctionScorer("prefer shorter SQL", lambda q, s: -len(s)),
        FunctionScorer("keyword rules (SELECT *, CROSS JOIN)",
                       lambda q, s: -float(("SELECT *" in s.upper()) or ("CROSS JOIN" in s.upper()))),
        FunctionScorer("guardrail flags", rules),
    ]


class FeatureLR:
    """Logistic regression on hand-built feature differences (a linear Bradley-Terry model)."""

    name = "feature logistic regression"

    def __init__(self, weights: np.ndarray, scale: np.ndarray):
        self.weights, self.scale = weights, scale

    @classmethod
    def fit(cls, pairs: list[tuple[str, str, str, float]], c: float = 1.0) -> "FeatureLR":
        """pairs: (question, better_sql, worse_sql, weight)."""
        from sklearn.linear_model import LogisticRegression

        diffs = np.array([np.subtract(vector(q, a), vector(q, b)) for q, a, b, _ in pairs])
        weights = np.array([w for *_, w in pairs])
        scale = np.abs(diffs).max(axis=0)
        scale[scale == 0] = 1.0
        x = np.vstack([diffs / scale, -diffs / scale])
        y = np.r_[np.ones(len(diffs)), np.zeros(len(diffs))]
        lr = LogisticRegression(C=c, fit_intercept=False, max_iter=5000)
        lr.fit(x, y, sample_weight=np.r_[weights, weights])
        return cls(lr.coef_[0], scale)

    def score(self, question, sqls):
        return [float(np.dot(np.array(vector(question, canonicalize(s))) / self.scale, self.weights)) for s in sqls]

    def top_weights(self, k: int = 12) -> list[tuple[str, float]]:
        order = np.argsort(-np.abs(self.weights))[:k]
        return [(FEATURE_NAMES[i], round(float(self.weights[i]), 3)) for i in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"features": FEATURE_NAMES, "weights": self.weights.tolist(),
                                    "scale": self.scale.tolist()}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "FeatureLR":
        d = json.loads(path.read_text())
        assert d["features"] == FEATURE_NAMES, "feature list changed; retrain with train_rm.py"
        return cls(np.array(d["weights"]), np.array(d["scale"]))


class EmbeddingLR:
    """Frozen sentence embeddings of the question and the SQL, then logistic regression.

    This is the spec's "logistic regression over embeddings" option. Each text is squeezed
    into one vector on its own, before the model sees the other text. It tests whether
    small edits such as ">" to ">=" survive that squeeze.
    Pair features: [sql, question * sql, |question - sql|]. The question vector alone is
    left out, because it is identical for both SQLs in a pair and would cancel.
    """

    name = "sentence embeddings + logistic regression"
    ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, weights: np.ndarray | None = None, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.ENCODER)
        self.encoder = AutoModel.from_pretrained(self.ENCODER).to(self.device).eval()
        self.weights = weights
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            batch = self.tokenizer(chunk, padding=True, truncation=True, max_length=MAX_LEN,
                                   return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                hidden = self.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vecs = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vecs = self.torch.nn.functional.normalize(vecs, dim=-1).cpu().numpy()
            self._cache.update(zip(chunk, vecs))
        return np.stack([self._cache[t] for t in texts])

    def features(self, question: str, sqls: Sequence[str]) -> np.ndarray:
        q = self.embed([question])[0]
        s = self.embed([canonicalize(x) for x in sqls])
        return np.hstack([s, q * s, np.abs(q - s)])

    def fit(self, pairs: list[tuple[str, str, str, float]], c: float = 1.0) -> "EmbeddingLR":
        from sklearn.linear_model import LogisticRegression

        diffs = np.array([self.features(q, [a])[0] - self.features(q, [b])[0] for q, a, b, _ in pairs])
        w = np.array([w for *_, w in pairs])
        lr = LogisticRegression(C=c, fit_intercept=False, max_iter=5000)
        lr.fit(np.vstack([diffs, -diffs]), np.r_[np.ones(len(diffs)), np.zeros(len(diffs))], sample_weight=np.r_[w, w])
        self.weights = lr.coef_[0]
        return self

    def score(self, question, sqls):
        return (self.features(question, sqls) @ self.weights).astype(float).tolist()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, weights=self.weights)

    @classmethod
    def load(cls, path: Path, device=None) -> "EmbeddingLR":
        return cls(np.load(path)["weights"], device=device)


class CombinedScorer:
    """Weighted sum of several scorers, each divided by its score scale."""

    def __init__(self, parts: list[tuple[Scorer, float, float]], name: str):
        self.parts, self.name = parts, name  # (scorer, weight, scale)

    def score(self, question, sqls):
        total = np.zeros(len(sqls))
        for scorer, weight, scale in self.parts:
            if weight:
                total += weight * np.array(scorer.score(question, sqls)) / scale
        return total.tolist()


def load_scorer(key: str = "selected"):
    """Load a trained approach by its key in results/rm_comparison.json.

    "agent" is the agent's reward model, chosen on Claude's real validation candidates.
    "selected" is the pick on the synthetic validation pairs.
    """
    from .config import MODELS_DIR, RESULTS_DIR, ROOT

    comparison = json.loads((RESULTS_DIR / "rm_comparison.json").read_text())
    if key == "selected":
        key = comparison["selected_on_validation"]
    if key == "agent":  # chosen on Claude's real validation candidates by run_evals.py --split val
        name = json.loads((RESULTS_DIR / "agent_scorer.json").read_text())["agent_scorer"]
        key = next(k for k, v in comparison["approaches"].items() if v["name"] == name)
    info = comparison["approaches"][key]["info"]
    if key in ("features", "features-claude"):
        model = FeatureLR.load(MODELS_DIR / ("feature_lr.json" if key == "features" else "features_claude_lr.json"))
        model.name = comparison["approaches"][key]["name"]
        return model
    if key == "embeddings":
        return EmbeddingLR.load(MODELS_DIR / "embedding_lr.npz")
    if key == "combined":
        part, _ = info["parts"]
        return CombinedScorer([(load_scorer(part), 1.0, info["scales"][0]),
                               (load_scorer("features"), info["feature_weight"], info["scales"][1])],
                              comparison["approaches"][key]["name"])
    model_dir = ROOT / info["model_dir"]
    if not model_dir.exists():
        raise FileNotFoundError(f"{model_dir} not found. Run: python train_rm.py --only {key}")
    return RewardModel(model_dir, name=comparison["approaches"][key]["name"])


def pick_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RewardModel:
    """A pretrained cross-encoder fine-tuned to output one scalar reward for (question, SQL).

    The question and the SQL are read together, so attention can line up "last month"
    with the date filter or "revenue" with SUM(quantity * unit_price).
    """

    name = "cross-encoder reward model"

    def __init__(self, path_or_name: str | Path = DEFAULT_BASE, device=None, name: str | None = None):
        if name:
            self.name = name
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(str(path_or_name))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path_or_name), num_labels=1, dtype=torch.float32).to(self.device)
        self.model.eval()

    def forward(self, questions: Sequence[str], sqls: Sequence[str]):
        batch = self.tokenizer(list(questions), list(sqls), truncation=True, max_length=MAX_LEN,
                               padding=True, return_tensors="pt").to(self.device)
        return self.model(**batch).logits.squeeze(-1)

    def score(self, question, sqls, batch_size: int = 32):
        was_training = self.model.training
        self.model.eval()
        out: list[float] = []
        canon = [canonicalize(s) for s in sqls]
        with self.torch.no_grad():
            for i in range(0, len(canon), batch_size):
                chunk = canon[i:i + batch_size]
                out += self.forward([question] * len(chunk), chunk).float().cpu().tolist()
        if was_training:
            self.model.train()
        return out

    def save(self, path: Path, half: bool = True) -> None:
        path.mkdir(parents=True, exist_ok=True)
        model = self.model.to("cpu")
        if half:
            model = model.half()
        model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        self.model = model.float().to(self.device)
