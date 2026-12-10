"""Draw the README figures from saved results (no API key, no models).

    python make_figures.py    # writes results/figures/*.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sqlrm.config import RESULTS_DIR

OUT = RESULTS_DIR / "figures"


def selection_vs_n(res: dict) -> None:
    """End-to-end accuracy as the agent picks from more candidates."""
    ns = [1, 2, 4, 8]
    main = res["main_scorer"]
    lines = [
        ("Ceiling: best candidate in the pool", res["e2e"][main]["oracle"], "#999999", "--"),
        ("Reward model trained with Claude pairs (agent)", res["e2e"][main]["rm+checks"], "#1f77b4", "-"),
        ("Majority vote on results", res["e2e"][main]["vote"], "#2ca02c", "-"),
        ("Reward model, synthetic data only (MiniLM)", res["e2e"]["MiniLM cross-encoder"]["rm+checks"], "#ff7f0e", "-"),
        ("Hand-built features, synthetic data only", res["e2e"]["feature logistic regression"]["rm+checks"],
         "#d62728", "-"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, table, color, style in lines:
        ax.plot(ns, [100 * table[str(n)] for n in ns], style, marker="o", color=color, label=label, linewidth=2)
    ax.axhline(100 * res["standard_answer"], color="black", linewidth=1, linestyle=":",
               label=f"Claude's standard answer, no selection ({100 * res['standard_answer']:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("Candidates the agent picks from (N)")
    ax.set_ylabel("Questions answered correctly (%)")
    ax.set_title(f"Selection on {res['questions']} held-out test questions")
    ax.set_ylim(75, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "selection_vs_n.png", dpi=150)
    plt.close(fig)


def synthetic_vs_real(res: dict, comparison: dict) -> None:
    """Pairwise accuracy on synthetic test pairs against Claude's real mistakes."""
    synth = {v["name"]: v["test"]["pairwise_accuracy"] for v in comparison["approaches"].values()}
    real = {k: v["pairwise_accuracy"] for k, v in res["real_pairs"]["by_scorer"].items()}
    names = sorted(real, key=lambda k: real[k])
    short = {n: " ".join(n.replace("cross-encoder", "").replace("logistic regression", "LR").split()).replace(" ,", ",")
             for n in names}
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    y = range(len(names))
    ax.barh([i + 0.2 for i in y], [100 * synth[n] for n in names], height=0.4, color="#bbbbbb",
            label="Synthetic (good, bad) test pairs")
    ax.barh([i - 0.2 for i in y], [100 * real[n] for n in names], height=0.4, color="#1f77b4",
            label="Claude's real (correct, wrong) pairs")
    ax.axvline(50, color="black", linewidth=1, linestyle=":")
    ax.set_yticks(list(y), [short[n] for n in names], fontsize=8)
    ax.set_xlabel("Pairwise accuracy (%); 50% = chance")
    ax.set_title("Synthetic accuracy does not carry over to Claude's real mistakes", fontsize=11)
    ax.set_xlim(0, 100)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "synthetic_vs_real.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((RESULTS_DIR / "e2e_test.json").read_text())
    comparison = json.loads((RESULTS_DIR / "rm_comparison.json").read_text())
    selection_vs_n(res)
    synthetic_vs_real(res, comparison)
    print(f"Wrote {', '.join(p.name for p in sorted(OUT.glob('*.png')))} to {OUT}")


if __name__ == "__main__":
    main()
