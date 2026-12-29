"""Inspect tasks: predict the sign (signs30, signs100) or name the paper (papers100)."""
import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, grouped, scorer
from inspect_ai.solver import generate

DATA = Path(__file__).resolve().parent / "data"


@scorer(metrics=[grouped(accuracy(), "task")])
def sign_match():
    async def score(state, target):
        # Small models often break the JSON, so read only the sign field.
        found = re.search(
            r'predicted_sign"?\s*:\s*"?\s*(\+|-|none|null|mixed)', state.output.completion, re.I
        )
        sign = found.group(1).lower().replace("null", "none") if found else None
        return Score(
            value=CORRECT if sign == target.text.lower() else INCORRECT,
            answer=sign or "invalid",
            explanation=state.output.completion,
        )

    return score


@task
def signs30():
    return Task(dataset=json_dataset(str(DATA / "signs30.jsonl")), solver=generate(), scorer=sign_match())


@task
def signs100():
    return Task(dataset=json_dataset(str(DATA / "signs100.jsonl")), solver=generate(), scorer=sign_match())


@task
def papers100():
    # Graded afterwards, in export_results.py.
    return Task(dataset=json_dataset(str(DATA / "papers100.jsonl")), solver=generate())
