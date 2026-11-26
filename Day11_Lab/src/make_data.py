"""Recreate the Day 10 split and build the few-shot prompt from TRAIN data only.

Usage: uv run python -m src.make_data [path/to/tickets_labelled.csv]
Uses the same settings as Day 10: test_size=0.2, stratified, random_state=42.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .classifier import load_prompt

SEED = 42
EXAMPLES_PER_CLASS = 2


def main(csv_path: str = "data/tickets_labelled.csv") -> None:
    df = pd.read_csv(csv_path)
    df["text"] = df["title"] + ". " + df["description"]
    train, test = train_test_split(df, test_size=0.2, stratify=df["priority"],
                                   random_state=SEED)
    cols = ["ticket_id", "text", "priority"]
    Path("data").mkdir(exist_ok=True)
    train[cols].to_csv("data/train_set.csv", index=False)
    test[cols].to_csv("data/test_set.csv", index=False)

    # Few-shot examples: chosen from the training split only (no test leakage).
    shots = train.groupby("priority").sample(EXAMPLES_PER_CLASS, random_state=SEED)
    shots = shots.sample(frac=1, random_state=SEED)  # mix the order of classes
    blocks = ["Examples:"]
    for _, r in shots.iterrows():
        blocks.append(f"<example>\n<ticket>\n{r['text']}\n</ticket>\n"
                      f'Answer: {{"priority": "{r["priority"]}"}}\n</example>')
    few_shot = load_prompt("prompts/zero_shot_v1.txt") + "\n\n" + "\n".join(blocks) + "\n"
    Path("prompts/few_shot_v1.txt").write_text(few_shot, encoding="utf-8")
    print(f"train={len(train)} test={len(test)} few-shot examples={len(shots)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
