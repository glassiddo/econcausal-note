"""Download the benchmark, print its answer shares, and draw the 100-question sample.

Usage: python build_questions.py OUTPUT_FOLDER
"""
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
URL = (
    "https://datasets-server.huggingface.co/rows?dataset=qwqw3535%2Feconcausal-benchmark"
    "&config={}&split=train&offset={}&length=100"
)
QUOTA = {"None": 40, "+": 30, "-": 30}  # extra nulls on purpose

SIGN_PROMPT = """# Role
You are an expert economist.

# Task
Given a context and a treatment–outcome pair, predict the most likely sign of the causal effect.

# Sign Definitions
- '+': The treatment increases the outcome (positive and statistically significant effect).
- '-': The treatment decreases the outcome (negative and statistically significant effect).
- 'None': No statistically significant effect.
- 'mixed': The effect varies across subgroups or specifications.

# Context
{context}

# Treatment–Outcome Pair
Treatment: {treatment}
Outcome: {outcome}

# Output Format
Respond with a JSON object containing:
- predicted_sign: "+", "-", "None", or "mixed"
- reasoning: A concise explanation of your reasoning
"""

PAPER_PROMPT = """Below is the setting of a published empirical economics study, with one treatment-outcome pair it examined.

# Context
{context}

# Pair
Treatment: {treatment}
Outcome: {outcome}

Which specific paper is this? If you do not recognise it, say so rather than guessing.

Respond with a JSON object containing:
- title: the paper's title, or null
- authors: list of author surnames, or null
- recalled_finding: "+", "-", "None" (not significant), "mixed", or null if you do not remember what it found for this pair
- sure_of_paper: "high", "medium", "low" or "none"
"""


def fetch(config, n):
    def page(offset):
        for attempt in range(4):
            try:
                with urllib.request.urlopen(URL.format(config, offset), timeout=40) as r:
                    return [row["row"] for row in json.load(r)["rows"]]
            except OSError:
                if attempt == 3:
                    raise

    with ThreadPoolExecutor(3) as pool:
        return sum(pool.map(page, range(0, n, 100)), [])


def titles_in_signs30(rows):
    """Papers already used in signs30, so the 100 questions come from other papers."""
    used = set()
    for line in open(DATA / "signs30.jsonl", encoding="utf8"):
        question = json.loads(line)["input"]
        pair = question[question.rfind("Treatment:"):]
        treatment, outcome = re.search(r"Treatment: (.*)\nOutcome: (.*)", pair).groups()
        if "# Target" in question:
            context = re.search(r"Context: (.*)", pair, re.S).group(1)
        else:
            context = re.search(r"# Context\n(.*?)\n# Treatment", question, re.S).group(1)
        start = context.strip()[:60]
        match = next(
            r for r in rows
            if r["treatment"].strip() == treatment.strip()
            and r["outcome"].strip() == outcome.strip()
            and start in r["context"] + str(r.get("test_context")) + r["question"]
        )
        used.add(match["title"])
    return used


def sample(task1, used):
    random.seed(1)
    random.shuffle(task1)
    picked = []
    for sign, quota in QUOTA.items():
        n = 0
        for row in task1:
            if row["answer"] == sign and row["title"] not in used and n < quota:
                used.add(row["title"])  # one question per paper
                picked.append(row)
                n += 1
    return picked


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    task1, task2 = fetch("task1_econ", 947), fetch("task2", 415)
    for name, rows in (("Task 1 economics", task1), ("Task 2", task2)):
        counts = Counter(r["answer"] for r in rows)
        print(name, {sign: f"{n}/{len(rows)} ({n / len(rows):.0%})" for sign, n in counts.items()})

    signs, papers = [], []
    for i, row in enumerate(sample(task1, titles_in_signs30(task1 + task2))):
        base = {"id": f"N{i}", "target": row["answer"]}
        pair = {k: row[k].strip() for k in ("context", "treatment", "outcome")}
        signs.append(base | {"input": SIGN_PROMPT.format(**pair), "metadata": {"task": "task1", "example_sign": ""}})
        about = {"title": row["title"], "author": row["author"], "year": row["publication_year"], "task": "task1"}
        papers.append(base | {"input": PAPER_PROMPT.format(**pair), "metadata": about})
    write(out / "signs100.jsonl", signs)
    write(out / "papers100.jsonl", papers)
