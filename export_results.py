"""Turn Inspect logs into a CSV file in results/.

Usage: python export_results.py OUTPUT_CSV SIGNS_LOG [PAPERS100_LOG]
"""
import csv
import json
import re
import sys
import unicodedata

from inspect_ai.log import read_eval_log

STOPWORDS = set("the of and in a an on for to from evidence with by is are at how do does".split())


def plain(text):
    return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()


def title_words(title):
    return set(re.findall(r"[a-z0-9]+", plain(title))) - STOPWORDS


def read_json(text):
    found = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(found.group(0))
    except (AttributeError, json.JSONDecodeError):
        return {}


def names_paper(reply, title, authors):
    """At least half the title words and half the authors' surnames must match."""
    said, true = title_words(reply.get("title")), title_words(title)
    overlap = len(said & true) / max(1, min(len(said), len(true)))
    surnames = [plain(a).split()[-1] for a in authors.split(",") if plain(a).split()]
    said_authors = plain(" ".join(map(str, reply.get("authors") or [])))
    return overlap >= 0.5 and sum(s in said_authors for s in surnames) / len(surnames) >= 0.5


def samples(path):
    return {s.id: s for s in read_eval_log(path).samples}


def sign_row(s):
    score = next(iter(s.scores.values()))
    return {"id": s.id, "true_sign": s.target.lower(), "predicted_sign": score.answer, "correct": int(score.value == "C")}


def write(path, rows):
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    out, signs = sys.argv[1], samples(sys.argv[2])
    if len(sys.argv) == 3:
        write(out, [sign_row(s) | {"reply": s.output.completion} for s in signs.values()])
        sys.exit()

    papers = samples(sys.argv[3])
    rows = []
    for i, s in signs.items():
        reply, about = read_json(papers[i].output.completion), papers[i].metadata
        rows.append(sign_row(s) | {
            "paper_named": int(names_paper(reply, about["title"], about["author"])),
            "said_title": reply.get("title"),
            "said_authors": ", ".join(map(str, reply.get("authors") or [])),
            "true_title": about["title"],
            "true_authors": about["author"],
        })
    write(out, rows)
