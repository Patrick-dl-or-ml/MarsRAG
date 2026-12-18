"""Input integrity checks shared by collection, evaluation and the demo."""
import csv
import hashlib
import json
import math
from pathlib import Path

from backend.retrieval import texts

DATA = Path(__file__).parent / "data"
SNAPSHOT = DATA / "cosines.json"
LANG = {"T": "zh", "P": "zh", "D": "zh", "E": "en", "F": "fr"}


def questions():
    bank = {}
    for filename in ("queries.csv", "french.csv"):
        with (DATA / filename).open(encoding="utf-8", newline="") as stream:
            for key, language, question in list(csv.reader(stream))[1:]:
                if key in bank or not question.strip() or LANG.get(key[-1]) != language:
                    raise ValueError(f"Invalid query {key}")
                bank[key] = question
    if set(bank) != {d + group for d in texts() for group in LANG}:
        raise ValueError("Expected one question of each type per document")
    return bank


def fingerprint(bank):
    content = json.dumps([texts(), bank], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


def load_scores(bank, path=SNAPSHOT):
    data = json.loads(path.read_text(encoding="utf-8"))
    docs = texts()
    scores = data["scores"]
    if data["sha256"] != fingerprint(bank) or scores.keys() != bank.keys():
        raise ValueError("Stale query or document snapshot. Run python -m evaluation.collect")
    for key, row in scores.items():
        if row.keys() != docs.keys() or not all(math.isfinite(v) and -1 <= v <= 1 for v in row.values()):
            raise ValueError(f"Invalid cosine scores for {key}")
    return scores
