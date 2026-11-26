"""Compare the Day 10 ML baseline with LLM zero-shot and few-shot on the SAME test set.

Examples:
  uv run python -m src.evaluate --dry-run --runs 1      # no API calls
  uv run python -m src.evaluate --runs 3                # real Gemini calls
  uv run python -m src.evaluate --runs 1 --limit 40 --delay 6   # small, rate-limit friendly
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from .classifier import GeminiBackend, KeywordBackend, LLMClassifier, load_prompt
from .costs import PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M, cost_usd
from .schema import LABELS

SEED = 42
RESULTS = Path("results")


def run_ml_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=SEED)),
    ])
    pipe.fit(train["text"], train["priority"])
    preds, lats = [], []
    for text in test["text"]:
        t0 = time.perf_counter()
        preds.append(pipe.predict([text])[0])
        lats.append(time.perf_counter() - t0)
    y = test["priority"]
    return {
        "name": "ML baseline (TF-IDF + LogReg)",
        "acc_mean": accuracy_score(y, preds), "acc_std": 0.0,
        "f1_mean": f1_score(y, preds, average="macro"), "f1_std": 0.0,
        "cost_per_1k": 0.0, "p95_latency": float(np.percentile(lats, 95)),
        "fallback_rate": 0.0, "avg_attempts": 1.0,
        "report": classification_report(y, preds, labels=LABELS, digits=3, zero_division=0),
    }


def run_llm_variant(name: str, clf: LLMClassifier, test: pd.DataFrame, runs: int,
                    delay: float, log_rows: list) -> dict:
    accs, f1s, costs, lats, fallbacks, attempts = [], [], [], [], [], []
    last_report = ""
    for run in range(1, runs + 1):
        preds = []
        for _, row in test.iterrows():
            res = clf.classify(row["text"])
            preds.append(res.priority)
            c = cost_usd(res.input_tokens, res.output_tokens)
            costs.append(c)
            lats.append(res.latency_s)
            fallbacks.append(res.fallback)
            attempts.append(res.attempts)
            log_rows.append({
                "variant": name, "run": run, "ticket_id": row["ticket_id"],
                "true": row["priority"], "pred": res.priority,
                "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                "latency_s": round(res.latency_s, 4), "attempts": res.attempts,
                "fallback": res.fallback, "cost_usd": c, "error": res.error,
            })
            if delay:
                time.sleep(delay)
        y = test["priority"]
        accs.append(accuracy_score(y, preds))
        f1s.append(f1_score(y, preds, average="macro"))
        last_report = classification_report(y, preds, labels=LABELS, digits=3,
                                            zero_division=0)
        print(f"  {name} run {run}/{runs}: acc={accs[-1]:.3f} macroF1={f1s[-1]:.3f}")
    return {
        "name": name,
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
        "cost_per_1k": float(np.mean(costs)) * 1000,
        "p95_latency": float(np.percentile(lats, 95)),
        "fallback_rate": float(np.mean(fallbacks)), "avg_attempts": float(np.mean(attempts)),
        "report": last_report,
    }


def write_markdown(rows: list[dict], n_test: int, runs: int, model: str, dry: bool) -> None:
    note = " (DRY RUN: fake keyword backend, not real LLM results)" if dry else ""
    lines = [
        "# Comparison: LLM ticket classifier vs ML baseline", "",
        f"Test tickets: {n_test} (same split as Day 10, seed {SEED}). LLM runs per variant: {runs}.",
        f"Model: {model}{note}.",
        f"Prices used: ${PRICE_INPUT_PER_M}/1M input tokens, ${PRICE_OUTPUT_PER_M}/1M output tokens.", "",
        "| Approach | Accuracy | Macro-F1 | Cost per 1k tickets (USD) | p95 latency (s) | Fallback rate | Avg attempts |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['acc_mean']:.3f} \u00b1 {r['acc_std']:.3f} | "
            f"{r['f1_mean']:.3f} \u00b1 {r['f1_std']:.3f} | {r['cost_per_1k']:.4f} | "
            f"{r['p95_latency']:.3f} | {r['fallback_rate']:.1%} | {r['avg_attempts']:.2f} |")
    lines += ["", "(\u00b1 is the standard deviation across runs.)", ""]
    for r in rows:
        lines += [f"## Per-class report: {r['name']}", "```", r["report"], "```", ""]
    lines += ["## Recommendation", "", "TODO: write your own recommendation here (accuracy vs cost vs "
              "latency, label noise, when to choose each approach).", ""]
    (RESULTS / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="use only N test tickets (0 = all)")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between calls")
    ap.add_argument("--dry-run", action="store_true", help="fake backend, no API calls")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    train = pd.read_csv("data/train_set.csv")
    test = pd.read_csv("data/test_set.csv")
    if args.limit and args.limit < len(test):
        test = test.sample(args.limit, random_state=SEED).reset_index(drop=True)

    backend = KeywordBackend() if args.dry_run else GeminiBackend()
    model = "keyword-fake" if args.dry_run else backend.model
    variants = {
        "LLM zero-shot": load_prompt("prompts/zero_shot_v1.txt"),
        "LLM few-shot": load_prompt("prompts/few_shot_v1.txt"),
    }

    print(f"Test tickets: {len(test)}")
    rows, log_rows = [run_ml_baseline(train, test)], []
    for name, prompt in variants.items():
        print(f"Running {name} ...")
        clf = LLMClassifier(backend, prompt, max_retries=2, backoff_s=15)
        rows.append(run_llm_variant(name, clf, test, args.runs, args.delay, log_rows))

    pd.DataFrame(log_rows).to_csv(RESULTS / "calls_log.csv", index=False)
    write_markdown(rows, len(test), args.runs, model, args.dry_run)
    print("\nSaved results/calls_log.csv and results/comparison.md")
    for r in rows:
        print(f"{r['name']:32s} acc={r['acc_mean']:.3f} f1={r['f1_mean']:.3f} "
              f"cost/1k=${r['cost_per_1k']:.4f} p95={r['p95_latency']:.3f}s")


if __name__ == "__main__":
    main()
