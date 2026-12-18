"""Collect a fresh, local-only Qwen cosine matrix for retrieval replay."""
import argparse
import json
from pathlib import Path

import httpx
from backend.retrieval import OLLAMA, document_vectors, embed, similarities
from .dataset import fingerprint, questions


def collect(model, output):
    bank = questions()
    with httpx.Client(base_url=OLLAMA, trust_env=False) as client:
        models = client.get("/api/tags").raise_for_status().json()["models"]
        digest = next((m["digest"] for m in models if m["name"] == model), None)
        if not digest:
            raise ValueError(f"Install {model} in local Ollama first")
    matrix = document_vectors(model)
    print(f"Encoded {len(matrix)} documents", flush=True)
    vectors = embed(model, list(bank.values()))
    data = {"model": model, "digest": digest, "dimensions": len(vectors[0]),
            "sha256": fingerprint(bank),
            "scores": {key: similarities(v, matrix) for key, v in zip(bank, vectors, strict=True)}}
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {len(vectors)} query rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--output", type=Path, default=Path("runs/cosines.json"))
    args = parser.parse_args()
    collect(args.model, args.output)
