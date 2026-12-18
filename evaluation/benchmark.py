"""Recompute rankings and paired comparisons from local measurements."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from statistics import mean

from backend.retrieval import METHODS, rankings, texts
from .dataset import DATA, LANG, SNAPSHOT, load_scores, questions


def group(key):
    # Keep all five variants of each document together in the query split.
    return "test" if int(key[1:3]) % 4 == 0 else "dev"


def metrics(ranks):
    return {"n": len(ranks), "hits1": ranks.count(1),
            "hits5": sum(1 <= r <= 5 for r in ranks),
            "mrr5": round(mean(1/r if 1 <= r <= 5 else 0 for r in ranks), 5)}


def compare(ranks, left, right, cutoff=5):
    """Paired bootstrap over documents, resampling all five questions jointly."""
    def hit(rank):
        return int(1 <= rank <= cutoff)

    deltas = Counter()
    for key, row in ranks.items():
        deltas[key[:3]] += hit(row[left]) - hit(row[right])
    values = list(deltas.values())
    rng = random.Random(20261218)
    draws = sorted(100 * sum(rng.choices(values, k=len(values))) / len(ranks)
                   for _ in range(10000))
    return {"delta_pp": 100 * sum(values) / len(ranks),
            "interval95_pp": [draws[249], draws[9749]]}


def legacy(bank):
    """Audit scoped RAGFlow results separately. Never pool with full-corpus runs."""
    expected = {key for key in bank if key[-1] != "F"}
    hits = {w: set() for w in (0.2, 0.5, 0.8)}
    seen = set()
    docs = texts()
    empty = set()
    for line in (DATA / "ragflow.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        key, w, row = item["id"], item["w"], item["docs"]
        if ((w, key) in seen or len(set(row)) != len(row)
                or any(doc not in docs or doc[0] != key[0] for doc in row)):
            raise ValueError("Malformed RAGFlow ranking")
        seen.add((w, key))
        if key[:3] in row[:5]:
            hits[w].add(key)
        if w == 0.8 and not row:
            empty.add(key)
    if seen != {(w, key) for w in hits for key in expected}:
        raise ValueError("Incomplete historical batch")
    lost = hits[0.2] - hits[0.8]
    return {"n": len(expected), "hits5": {str(w): len(ids) for w, ids in hits.items()},
            "lost_by_type": dict(Counter(k[-1] for k in lost)),
            "gained": len(hits[0.8] - hits[0.2]), "lost_to_empty": len(lost & empty)}


def evaluate(snapshot=SNAPSHOT):
    bank = questions()
    scores = load_scores(bank, snapshot)
    ranks = {}
    for key, query in sorted(bank.items()):
        results = rankings(query, scores[key])
        ranks[key] = {method: ids.index(key[:3]) + 1 if key[:3] in ids else 0
                      for method, ids in results.items()}
    report = {"legacy": legacy(bank)}
    groups = {"all": list(ranks)}
    for subset in ("dev", "test"):
        groups[subset] = [q for q in ranks if group(q) == subset]
    for lang in ("zh", "en", "fr"):
        groups[lang] = [q for q in ranks if LANG[q[-1]] == lang]
    for subset, keys in groups.items():
        report[subset] = {m: metrics([ranks[q][m] for q in keys]) for m in METHODS}
    report["paired_r5"] = {m: compare(ranks, "adaptive", m) for m in ("rrf", "dense")}
    return report, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=SNAPSHOT)
    parser.add_argument("--out", type=Path, default=Path("runs/replay"))
    args = parser.parse_args()
    report, ranks = evaluate(args.scores)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "ranks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "split", *METHODS])
        for key, row in ranks.items():
            writer.writerow([key, group(key), *[row[m] for m in METHODS]])
    summary = json.dumps(report, indent=2, sort_keys=True)
    (args.out / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print("Subset   Method       Hits@1   Hits@5   MRR@5")
    for subset in ("all", "dev", "test", "zh", "en", "fr"):
        for method, row in report[subset].items():
            print(f"{subset:8} {method:11} {row['hits1']:3}/{row['n']:<3}  "
                  f"{row['hits5']:3}/{row['n']:<3}  {row['mrr5']:.5f}")
    print("Adaptive vs baseline, Recall@5 in percentage points", report["paired_r5"])
    print("Scoped, historical RAGFlow", report["legacy"])


if __name__ == "__main__":
    main()
