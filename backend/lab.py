"""Read-only retrieval demo. No RAGFlow credentials or uploaded files needed."""
from functools import lru_cache
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
import httpx
from pydantic import BaseModel, Field

from evaluation.dataset import DATA, load_scores, questions
from .archive import records
from .retrieval import document_vectors, embed, lexical_weight, rankings, similarities

router = APIRouter()


@lru_cache(maxsize=1)
def examples():
    bank = questions()
    return {q: k for k, q in bank.items()}, load_scores(bank)


@router.get("/", include_in_schema=False)
def lab():
    return FileResponse(DATA.parents[1] / "frontend" / "lab.html")


@router.get("/api/examples")
def list_examples():
    bank, _ = examples()
    return {"questions": {k: q for q, k in bank.items()},
            "live": bool(os.environ.get("MARSRAG_EMBED_MODEL", "").strip())}


class Search(BaseModel):
    query: str = Field(min_length=1, max_length=240)


@router.post("/api/compare")
def compare(request: Search):
    query = request.query.strip()
    if not query:
        raise HTTPException(422, "Enter a query.")
    bank, snapshot = examples()
    key = bank.get(query)
    model = os.environ.get("MARSRAG_EMBED_MODEL", "").strip()
    if key:
        scores, mode = snapshot[key], "replay"
    elif model:
        try:
            scores = similarities(embed(model, [query])[0], document_vectors(model))
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as error:
            raise HTTPException(503, "Check the local Ollama service and embedding model.") from error
        mode = "live"
    else:
        scores, mode = None, "lexical"
    ordered = rankings(query, scores)
    top = {m: ids[:5] for m, ids in ordered.items()}
    visible = {doc for ids in top.values() for doc in ids}
    evidence = {d.key: {"title": d.title, "paragraphs": d.paragraphs, "source": d.source}
                for d in records() if d.key in visible}
    return {"mode": mode, "example": key, "target": key[:3] if key else None,
            "weight": lexical_weight(query) if scores else None,
            "rankings": top, "documents": evidence}
