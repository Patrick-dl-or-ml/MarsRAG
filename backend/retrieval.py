"""Small-corpus ranking. No document labels or query IDs enter the ranker."""
from functools import lru_cache
import math
import re

import httpx

from .archive import records, search_archive, tokens

OLLAMA = "http://127.0.0.1:11434"
METHODS = ("bm25", "dense", "rrf", "adaptive")


def texts():
    return {d.key: re.sub(r"https?://\S+", "", "\n".join((d.title, *d.paragraphs))).strip()
            for d in records()}


@lru_cache(maxsize=1)
def vocabulary():
    return {term for doc in records() for term in doc.counts}


def lexical_weight(query):
    """Favor semantics when few distinct query terms occur in the corpus."""
    terms = set(tokens(query))
    coverage = len(terms & vocabulary()) / max(1, len(terms))
    return 0.05 + 0.40 * coverage


def fuse(sparse, dense, weight, k=10):
    """Weighted reciprocal rank fusion. Missing candidates contribute zero."""
    scores = {}
    for ranking, coefficient in ((sparse, weight), (dense, 1 - weight)):
        for rank, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0) + coefficient / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def rankings(query, scores=None):
    sparse = [d["key"] for d in search_archive(query, limit=len(records()))]
    result = {"bm25": sparse}
    if scores is not None:
        dense = sorted(scores, key=lambda key: (-scores[key], key))
        result.update(dense=dense, rrf=fuse(sparse, dense, 0.5),
                      adaptive=fuse(sparse, dense, lexical_weight(query)))
    return result


def embed(model, inputs):
    """Use only the local service. Never silently truncate input or drop a row."""
    vectors = []
    with httpx.Client(base_url=OLLAMA, timeout=90, trust_env=False) as client:
        for start in range(0, len(inputs), 16):
            batch = inputs[start:start + 16]
            response = client.post("/api/embed", json={
                "model": model, "input": batch, "truncate": False,
            })
            response.raise_for_status()
            rows = response.json()["embeddings"]
            if len(rows) != len(batch):
                raise ValueError("Unexpected number of embeddings")
            for row in rows:
                norm = math.sqrt(math.fsum(x * x for x in row))
                if not norm or not math.isfinite(norm):
                    raise ValueError("Invalid embedding")
                vectors.append([x / norm for x in row])
    return vectors


@lru_cache(maxsize=1)
def document_vectors(model):
    corpus = texts()
    return dict(zip(corpus, embed(model, list(corpus.values())), strict=True))


def similarities(vector, matrix):
    return {key: round(math.fsum(a * b for a, b in zip(vector, row, strict=True)), 7)
            for key, row in matrix.items()}
