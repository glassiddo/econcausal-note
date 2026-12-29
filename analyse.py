"""Print the figures from my own runs."""
import csv
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def read(name):
    with open(RESULTS / name, encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def share_correct(rows):
    return f"{sum(int(r['correct']) for r in rows)}/{len(rows)}"


gemma = read("gemma3_1b_signs30.csv")
print("Gemma 3 1B predictions:", dict(Counter(r["predicted_sign"] for r in gemma)))

for model, file in (("Sonnet 5.6", "sonnet_5_6_100.csv"), ("Haiku 5.5", "haiku_5_5_100.csv")):
    rows = read(file)
    named = [r for r in rows if r["paper_named"] == "1"]
    not_named = [r for r in rows if r["paper_named"] == "0"]
    print(f"{model} named the paper: {len(named)}/{len(rows)}")
    print("  correct sign, papers it named:", share_correct(named))
    print("  correct sign, other papers:", share_correct(not_named))
