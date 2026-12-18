# MarsRAG

**Cross-language retrieval for Mars rover missions** · [Français](README.fr.md) · [中文](README.zh-CN.md) · [Technical report](docs/report.md)

How well can a French question find a Chinese source about Mars? MarsRAG compares keyword search, dense embeddings and two ways to combine them. The interactive lab shows the top five documents from each method alongside the original Chinese evidence, a French summary and a link to NASA or JPL.

[![French signal-delay question, four retrieval methods and the Chinese source](docs/lab.png)](docs/lab.png)

## Try it locally

Python 3.12, from the repository root on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open the [retrieval lab](http://127.0.0.1:8000/). Alternatively, `docker compose up --build` starts the local demo on the same port. The default mode needs no keys or model downloads.

1. **Start with C02F.** A French radio-delay question puts the right document second with equal fusion and first with adaptive fusion. Select each method to inspect the difference.
2. **Try M03P.** A colloquial question about rock storage exposes a failure of fusion. The target falls from rank five to six.
3. **Type RIMFAX.** New queries use live BM25 by default. The 200 labeled examples combine live BM25 with previously measured cosine scores. The screen identifies each mode.

[Mobile preview](docs/mobile.png) · [Chinese Q&A](http://127.0.0.1:8000/chat) · [API](http://127.0.0.1:8000/docs)

## Retrieval results

All four methods search the **same 40 Chinese documents** for 120 Chinese, 40 English and 40 French questions. Each question has one labeled document. Recall@5 measures whether that document appears in the first five results. Answer quality requires separate evaluation.

| Method | First place | Recall@5 | MRR@5 | French first place |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 135/200 | 74.0% | 0.70250 | 16/40 |
| Qwen3 Embedding 0.6B | 183/200 | 99.5% | 0.94575 | 39/40 |
| Equal reciprocal rank fusion | 167/200 | 98.5% | 0.89708 | 29/40 |
| Adaptive reciprocal rank fusion | 183/200 | 99.5% | 0.94808 | 38/40 |

The two strongest methods miss different documents. Dense retrieval also wins on first place in the 50-query grouped test subset, 49 to 48. This small, constructed benchmark offers no clear evidence that adaptive fusion outperforms dense retrieval. [Protocol and errors](docs/report.md) · [Individual ranks](evaluation/results/ranks.csv) · [Metrics](evaluation/results/metrics.json)

## Reproduce the experiment

```sh
python -m unittest discover -s tests -v
python -m evaluation.benchmark
diff -ru evaluation/results runs/replay
```

The replay validates a hash of every indexed text and query, recomputes all rankings and estimates paired intervals using 10,000 document-level bootstrap draws. It also checks a separate historical RAGFlow run. No network access is required after installing dependencies.

To regenerate the cosine matrix, start Ollama locally with `qwen3-embedding:0.6b` installed. Keep fresh measurements in `runs/` to preserve the published snapshot.

```sh
python -m evaluation.collect
python -m evaluation.benchmark --scores runs/cosines.json --out runs/fresh
```

To enable semantic search for **new** questions, set `MARSRAG_EMBED_MODEL=qwen3-embedding:0.6b` in a local `.env` and restart the Python server. Ollama must be reachable at `127.0.0.1:11434` from the server. The supplied container runs the offline demo. Example queries continue to replay the published experiment.

## Optional RAGFlow workspace

The original Chinese application at `/chat` offers seven fixed examples, source viewing and BM25 search without credentials. For live Q&A, copy [the configuration template](.env.example) to `.env`, set the RAGFlow root URL and API key, and restart the Python service. Configure chat and embedding models on your RAGFlow instance. Use `/knowledge` to create a collection, upload TXT, PDF or DOCX files, and run parsing.

The [integration check](tests/verify_mars.py) can create missing collections, upload the bundled TXT notes, trigger parsing and open chat sessions with `python -m tests.verify_mars --import-samples`. Use a dedicated test instance. Its outputs stay in `runs/`. The lab searches only bundled notes. RAGFlow manages its own index, chat generation and document uploads.

Keep the application on localhost. The workspace shares a single upstream API key and includes write and delete operations without per-user authentication.

## Code and data

- [BM25](backend/archive.py), [dense scoring and rank fusion](backend/retrieval.py), [lab API](backend/lab.py)
- [RAGFlow adapter and citation checks](backend/ragflow.py), [conversation support](backend/chat_support.py)
- [Data and provenance](docs/data.md), [evaluation code](evaluation/benchmark.py), [tests](tests/)

MarsRAG began as an NLP course project. The original software is available under the [MIT License](LICENSE). Mission sources, external software and model weights retain their own terms. No agency photographs, model weights, private credentials or course submission archives are distributed here.
