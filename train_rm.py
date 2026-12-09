"""Train every reward-model approach and compare them on the held-out test templates.

    python train_rm.py                          # train everything, then write the comparison
    python train_rm.py --only minilm            # train one approach (saved to results/scored/)
    python train_rm.py --report                 # rebuild the comparison from saved results only

Each approach saves its validation and test scores to results/scored/<key>.json, so
large models can be trained in separate processes on a machine with limited memory.

Protocol
- Hyperparameters and the choice of "best approach" use the VALIDATION templates only.
- Each approach is scored once on the TEST templates.
- The selected approach is compared with every other one question by question
  (paired bootstrap that resamples templates), so small but real gaps are visible.

Writes results/rm_comparison.json and results/rm_comparison.md.
"""
from __future__ import annotations

import argparse
import json
import time

from sqlrm import dataset, rm_eval
from sqlrm.config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from sqlrm.train import free_memory, seed_everything, train_cross_encoder, training_pairs

SCORED_DIR = RESULTS_DIR / "scored"
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
COMBO_WEIGHTS = [0.25, 0.5, 1.0, 2.0, 4.0]

MINILM = "cross-encoder/ms-marco-MiniLM-L6-v2"
# lrs: learning rates tried; the best is picked on validation. "same as minilm" reuses that pick.
# micro_groups: question groups per forward pass. Gradients are added up so every approach
# still takes steps of 8 groups. checkpointing trades compute for memory on the big model.
CROSS_ENCODERS = {
    "minilm": dict(base=MINILM, lrs=[3e-5, 1e-4], epochs=30, patience=5, micro_groups=8, checkpointing=False,
                   quality_pairs=True, name="MiniLM cross-encoder"),
    "minilm-no-quality-pairs": dict(base=MINILM, lrs="same as minilm", epochs=30, patience=5, micro_groups=8,
                                    checkpointing=False, quality_pairs=False,
                                    name="MiniLM cross-encoder, no less-bad pairs"),
    "modernbert": dict(base="answerdotai/ModernBERT-base", lrs=[5e-5], epochs=15, patience=4, micro_groups=1,
                       checkpointing=True, quality_pairs=True, name="ModernBERT-base cross-encoder"),
    # The RLHF loop: the same MiniLM recipe, with Claude's own labeled candidates added to training.
    "minilm-claude": dict(base=MINILM, lrs="same as minilm", epochs=30, patience=5, micro_groups=8,
                          checkpointing=False, quality_pairs=True, claude_pairs=True,
                          name="MiniLM cross-encoder + Claude pairs"),
}
ALL_KEYS = ["baselines", "features", "features-claude", "embeddings", *CROSS_ENCODERS]
CLAUDE_PAIRS = DATA_DIR / "claude_train_pairs.jsonl"


def claude_rows() -> list[dict]:
    if not CLAUDE_PAIRS.exists():
        raise SystemExit("Run python collect_claude_pairs.py first.")
    return [json.loads(l) for l in CLAUDE_PAIRS.read_text().splitlines() if l.strip()]


def log(s: str) -> None:
    print(s, flush=True)


def save_scored(key: str, name: str, kind: str, val, test, info=None) -> None:
    SCORED_DIR.mkdir(parents=True, exist_ok=True)
    (SCORED_DIR / f"{key}.json").write_text(json.dumps(
        {"key": key, "name": name, "kind": kind, "info": info or {}, "val": val, "test": test}))


def load_scored() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(SCORED_DIR.glob("*.json"))}


def best_c(fit, pairs, val_rows) -> float:
    """Regularization strength with the best validation accuracy. fit(pairs, c) returns a scorer."""
    best = None
    for c in C_GRID:
        acc = rm_eval.pairwise_accuracy(rm_eval.score_rows(val_rows, fit(pairs, c)))
        log(f"    C={c:<7} val pairwise {acc:.3f}")
        if best is None or acc > best[0]:
            best = (acc, c)
    return best[1]


def run_baselines(val, test):
    from sqlrm.scorers import baselines

    log("\nBaselines")
    for i, b in enumerate(baselines()):
        save_scored(f"baseline-{i}", b.name, "baseline", rm_eval.score_rows(val, b), rm_eval.score_rows(test, b))


def run_features(pairs, val, test, key="features"):
    from sqlrm.scorers import FeatureLR

    name = FeatureLR.name + (" + Claude pairs" if key.endswith("claude") else "")
    log(f"\n{name}")
    c = best_c(lambda p, c: FeatureLR.fit(p, c=c), pairs, val)
    model = FeatureLR.fit(pairs, c=c)
    model.name = name
    model.save(MODELS_DIR / ("feature_lr.json" if key == "features" else "features_claude_lr.json"))
    save_scored(key, name, "learned", rm_eval.score_rows(val, model), rm_eval.score_rows(test, model),
                {"C": c, "top_weights": model.top_weights(), "training_pairs": len(pairs)})


def run_embeddings(pairs, val, test):
    from sqlrm.scorers import EmbeddingLR

    log("\nSentence embeddings + logistic regression")
    encoder = EmbeddingLR()
    c = best_c(lambda p, c: encoder.fit(p, c=c), pairs, val)
    model = encoder.fit(pairs, c=c)
    model.save(MODELS_DIR / "embedding_lr.npz")
    save_scored("embeddings", model.name, "learned", rm_eval.score_rows(val, model), rm_eval.score_rows(test, model),
                {"C": c, "encoder": model.ENCODER})


def run_cross_encoder(key, train, val, test, args):
    cfg = CROSS_ENCODERS[key]
    if cfg["lrs"] == "same as minilm":
        saved = SCORED_DIR / "minilm.json"
        if not saved.exists():
            raise SystemExit("Train 'minilm' first: this variant reuses its learning rate.")
        lrs = [json.loads(saved.read_text())["info"]["chosen_lr"]]
    else:
        lrs = cfg["lrs"]
    log(f"\n{cfg['name']} ({cfg['base']})")
    runs = []
    for lr in lrs:
        log(f"  learning rate {lr:g}")
        start = time.time()
        rows = train + (claude_rows() if cfg.get("claude_pairs") else [])
        rm, hist = train_cross_encoder(
            cfg["base"], rows, val, MODELS_DIR / f"rm-{key}-lr{lr:g}", name=cfg["name"],
            epochs=args.epochs or cfg["epochs"], lr=lr, micro_groups=cfg["micro_groups"],
            gradient_checkpointing=cfg["checkpointing"], quality_pairs=cfg["quality_pairs"],
            patience=cfg["patience"], seed=args.seed, log=log)
        best = max(hist, key=lambda h: (h["val_pairwise"], h["val_top1"]))
        runs.append({"lr": lr, "best": best, "history": hist, "train_minutes": round((time.time() - start) / 60, 1),
                     "val": rm_eval.score_rows(val, rm), "test": rm_eval.score_rows(test, rm)})
        del rm
        free_memory()
    pick = max(runs, key=lambda r: (r["best"]["val_pairwise"], r["best"]["val_top1"]))
    save_scored(key, cfg["name"], "learned", pick["val"], pick["test"], {
        "base": cfg["base"], "chosen_lr": pick["lr"], "quality_pairs": cfg["quality_pairs"],
        "claude_pairs": bool(cfg.get("claude_pairs")),
        "model_dir": f"models/rm-{key}-lr{pick['lr']:g}", "train_minutes": pick["train_minutes"],
        "lr_search": [{"lr": r["lr"], "best_epoch": r["best"]["epoch"], "val_pairwise": r["best"]["val_pairwise"],
                       "val_top1": r["best"]["val_top1"], "train_minutes": r["train_minutes"]} for r in runs],
        "history": pick["history"]})


def report() -> dict:
    approaches = load_scored()
    if "features" not in approaches:
        raise SystemExit("No saved results. Run python train_rm.py first.")

    ce_keys = [k for k in CROSS_ENCODERS if k in approaches and not CROSS_ENCODERS[k].get("claude_pairs")]
    if ce_keys:
        ce = max(ce_keys, key=lambda k: rm_eval.pairwise_accuracy(approaches[k]["val"]))
        a, b = approaches[ce], approaches["features"]
        scales = [rm_eval.score_scale(a["val"]), rm_eval.score_scale(b["val"])]
        log(f"\nCombining {a['name']} with hand-built features")
        best_w, best_acc = None, -1.0
        for w in COMBO_WEIGHTS:
            acc = rm_eval.pairwise_accuracy(rm_eval.combine([a["val"], b["val"]], [1.0, w], scales))
            log(f"    feature weight {w:<4} val pairwise {acc:.3f}")
            if acc > best_acc:
                best_w, best_acc = w, acc
        approaches["combined"] = {
            "name": f"{a['name']} + hand-built features", "kind": "learned",
            "info": {"parts": [ce, "features"], "feature_weight": best_w, "scales": scales},
            "val": rm_eval.combine([a["val"], b["val"]], [1.0, best_w], scales),
            "test": rm_eval.combine([a["test"], b["test"]], [1.0, best_w], scales),
        }

    learned = [k for k, v in approaches.items() if v["kind"] == "learned"]
    selected = max(learned, key=lambda k: (rm_eval.pairwise_accuracy(approaches[k]["val"]),
                                           rm_eval.top1_accuracy(approaches[k]["val"])))
    results = {"selected_on_validation": selected, "approaches": {}, "paired_vs_selected": {}}
    for key, v in approaches.items():
        results["approaches"][key] = {
            "name": v["name"], "kind": v["kind"], "info": v["info"],
            "val_pairwise": round(rm_eval.pairwise_accuracy(v["val"]), 4),
            "val_top1": round(rm_eval.top1_accuracy(v["val"]), 4),
            "test": rm_eval.summarize(v["test"]),
        }
        if key != selected:
            results["paired_vs_selected"][key] = rm_eval.paired(approaches[selected]["test"], v["test"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "rm_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    md = render_markdown(results)
    (RESULTS_DIR / "rm_comparison.md").write_text(md)
    log("\n" + md)
    return results


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def render_markdown(res: dict) -> str:
    sel = res["selected_on_validation"]
    a = res["approaches"]
    t_sel = a[sel]["test"]
    lines = [
        "# Reward model comparison (synthetic test set)",
        "",
        f"Test set: {t_sel['questions']} questions from {t_sel['templates']} templates never seen in training, "
        f"{t_sel['pairs']} (good, bad) pairs. Intervals are 95% bootstrap intervals that resample whole templates.",
        "",
        f"Selected on validation: **{a[sel]['name']}**",
        "",
        "| Approach | Val pairwise | Test pairwise (95% CI) | Test top-1 (95% CI) |",
        "|---|---|---|---|",
    ]
    for key, v in sorted(a.items(), key=lambda kv: (kv[1]["kind"] != "baseline", kv[1]["test"]["pairwise_accuracy"])):
        t = v["test"]
        mark = " **(selected)**" if key == sel else ""
        lines.append(f"| {v['name']}{mark} | {_pct(v['val_pairwise'])} | {_pct(t['pairwise_accuracy'])} "
                     f"({_pct(t['pairwise_ci95'][0])} to {_pct(t['pairwise_ci95'][1])}) | "
                     f"{_pct(t['top1_accuracy'])} ({_pct(t['top1_ci95'][0])} to {_pct(t['top1_ci95'][1])}) |")
    lines += [
        "",
        f"## Paired comparison: {a[sel]['name']} minus each other approach",
        "",
        "Same test questions for both. A positive difference means the selected approach is better.",
        "",
        "| Other approach | Pairwise diff, points (95% CI) | Top-1 diff, points (95% CI) | Questions better / worse / tied |",
        "|---|---|---|---|",
    ]
    for key, p in sorted(res["paired_vs_selected"].items(), key=lambda kv: kv[1]["pairwise"]["difference"]):
        pw, t1 = p["pairwise"], p["top1"]
        lines.append(f"| {a[key]['name']} | {100 * pw['difference']:+.1f} ({100 * pw['ci95'][0]:+.1f} to "
                     f"{100 * pw['ci95'][1]:+.1f}) | {100 * t1['difference']:+.1f} ({100 * t1['ci95'][0]:+.1f} to "
                     f"{100 * t1['ci95'][1]:+.1f}) | {p['a_better_on']} / {p['b_better_on']} / {p['tied_on']} |")
    cats = sorted(t_sel["by"]["category"])
    lines += ["", "## Test pairwise accuracy by failure category", "",
              "| Approach | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for v in a.values():
        if v["kind"] == "baseline" and not any(s in v["name"] for s in ("longer", "keyword")):
            continue
        by = v["test"]["by"]["category"]
        lines.append(f"| {v['name']} | " + " | ".join(_pct(by[c]["accuracy"]) for c in cats) + " |")
    if "features" in a:
        lines += ["", "## Largest hand-built feature weights", "",
                  ", ".join(f"`{n}` {w:+.2f}" for n, w in a["features"]["info"]["top_weights"])]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=ALL_KEYS, help="train only these approaches")
    parser.add_argument("--report", action="store_true", help="only rebuild the comparison from saved results")
    parser.add_argument("--epochs", type=int, default=None, help="override the epoch limit (quick tests)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.report:
        seed_everything(args.seed)
        train, val, test = (dataset.load(s) for s in ("train", "val", "test"))
        pairs = training_pairs(train, quality_pairs=True)
        log(f"Questions: train {len(train)}, val {len(val)}, test {len(test)}. Training pairs: {len(pairs)}")
        for key in args.only or ALL_KEYS:
            start = time.time()
            if key == "baselines":
                run_baselines(val, test)
            elif key == "features":
                run_features(pairs, val, test)
            elif key == "features-claude":
                run_features(pairs + training_pairs(claude_rows(), quality_pairs=True), val, test, key)
            elif key == "embeddings":
                run_embeddings(pairs, val, test)
            else:
                run_cross_encoder(key, train, val, test, args)
            log(f"  [{key}: {(time.time() - start) / 60:.1f} min]")
            free_memory()
        if args.only:
            return
    report()


if __name__ == "__main__":
    main()
