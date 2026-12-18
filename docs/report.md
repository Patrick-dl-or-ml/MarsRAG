# How much should keyword matches count across languages?

*A retrieval study using Chinese Mars mission notes*
[Project](../README.md) · [Data card](data.md) · [Rankings](../evaluation/results/ranks.csv) · [Results](../evaluation/results/metrics.json)

## Summary

A French speaker asking about signal delay may share almost no words with a Chinese document about the Earth–Mars radio link. Adding lexical matches to a semantic ranking can then elevate unrelated documents. We compare four retrievers across 200 questions and 40 short mission notes. Dense retrieval and a coverage-weighted fusion rule both locate the target in the top five for 199 questions. Each misses a different question. Fixed equal weighting performs less well on first-place matches, especially for English and French.

## Motivation from an earlier system

The first prototype used RAGFlow to search one selected topic at a time. The experiment varied the keyword weight across 0.2, 0.5 and 0.8 for each of 160 Chinese and English questions. The [archived rankings](../evaluation/data/ragflow.jsonl) give 150, 149 and 125 top-five hits respectively.

Raising the weight from 0.2 to 0.8 lost 25 hits and gained none. Sixteen losses were in English, eight were colloquial Chinese and one involved a factual detail. In 23 losses the service returned no candidates. This pattern motivates a comparison where every method searches the same complete collection. It does not isolate the effect of a particular internal threshold.

The earlier pipeline used a PDF and an English DOCX in place of two Chinese text files. It selected a topic in advance and requested up to 24 chunks. The new experiment searches all 40 Chinese text files. Differences in corpus content, filters and scoring preclude a direct comparison of percentages across the two experiments.

## Evaluation design

The collection contains 12 communications notes, 16 mission notes and 12 instrument notes. Each has three Chinese questions and one question each in English and French. The [data card](data.md) describes construction and provenance. The same documents and queries enter every method. Neither the label nor the topic prefix enters the ranker.

Queries are grouped by their target documents. The test subset contains all five questions for every document whose numeric ID is divisible by four, yielding 50 questions across ten targets. The other 150 form the development subset. All 40 documents remain in the search index. This deterministic subdivision is a diagnostic breakdown of an already constructed collection. The original course questions were available during development. A genuinely blind external test remains necessary.

### Methods

1. **BM25** uses Chinese character bigrams, normalized Latin terms and numbers. Each distinct query term contributes once. The length and saturation parameters are b = 0.75 and k₁ = 1.5. The implementation drops zero-score documents.
2. **Dense** uses local Qwen3 Embedding 0.6B via Ollama. The encoder receives each title and body without URLs, and the raw question without a task prefix. The code normalizes 1,024-dimensional vectors and rounds cosine scores to seven decimal places for replay.
3. **Equal fusion** combines the two rankings with an equal coefficient for each.
4. **Adaptive fusion** sets the lexical coefficient from the proportion of distinct query terms seen at least once in any indexed text. This unsupervised heuristic needs no language label. The values are design choices, with no claim of optimality.

For lexical coverage *c* between zero and one, the adaptive weight is *w* = 0.05 + 0.40 × *c*. Both fusion variants use the same rank offset.

```text
score(d) = w / (10 + lexical_rank(d)) + (1 − w) / (10 + dense_rank(d))
```

Ranks start at one. A missing rank contributes zero, and document ID breaks ties. The [ranker](../backend/retrieval.py) operates independently of the RAGFlow chat pipeline.

### Measurement

Recall@5 is the fraction of questions with the single labeled document in the first five places. MRR@5 averages reciprocal rank, assigning zero beyond rank five or on a miss. To estimate uncertainty in a paired Recall@5 difference, the [evaluation script](../evaluation/benchmark.py) resamples 40 document groups with replacement 10,000 times, keeping all five questions together. Seed 20261218 fixes the draws. The reported percentile endpoints use ordered draws 250 and 9,750.

## Results

| Method | First place | Top five | MRR@5 | First place on grouped test |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 135/200 | 148/200 | 0.70250 | 33/50 |
| Dense | 183/200 | 199/200 | 0.94575 | 49/50 |
| Equal fusion | 167/200 | 197/200 | 0.89708 | 43/50 |
| Adaptive fusion | 183/200 | 199/200 | 0.94808 | 48/50 |

| First-place matches | Chinese | English | French |
| --- | ---: | ---: | ---: |
| BM25 | 102/120 | 17/40 | 16/40 |
| Dense | 105/120 | 39/40 | 39/40 |
| Equal fusion | 109/120 | 29/40 | 29/40 |
| Adaptive fusion | 108/120 | 37/40 | 38/40 |

Equal fusion leads on Chinese first-place matches. In English and French it loses ten first-place hits per language relative to dense retrieval. The adaptive rule recovers eight and nine of those counts respectively in aggregate. Its overall Recall@5 difference from equal fusion is +1.0 percentage point with a paired 95% interval of [0.0, 2.5]. Relative to dense retrieval it is 0.0 points with an interval of [−1.5, 1.5]. These comparisons do not establish superiority over dense retrieval.

## What fails?

| Query | Dense rank | Adaptive rank | Interpretation |
| --- | ---: | ---: | --- |
| C02F · Radio delay from Earth to Mars | 1 | 1 | Equal fusion places C02 second. A low lexical weight preserves the dense result. |
| C03P · Who takes over as Earth turns? | 6 | 3 | BM25 places the ground-station note first, helping fusion recover it. |
| M03P · Where do the drilled rocks end up? | 5 | 6 | BM25 omits the storage note. A small lexical contribution to other documents pushes it below the cutoff. |

Three additional live queries illustrate the limitations of the constructed benchmark. The French question about the travel time of a message from Mars returned C02 first. “Which instrument can see the layers underneath the rover without drilling?” returned S03, a spectroscopy note, ahead of the intended radar source S06. “毅力号为什么带了两台电脑？” returned the radio incident M05 first instead of the redundant computer note M14. These informal probes are outside the 200-question score. They motivate more paraphrases written without seeing the source texts.

## Scope and next steps

This study evaluates document retrieval. A correct source does not guarantee an accurate generated answer. In the earlier strict Q&A review, one of 15 factual responses identified both tilt limits and then contradicted itself about the driving limit. Citation markers only establish a link to a passage. Testing factual support requires separate claim-level review.

The collection has short notes, limited distractors, one label per question and no unanswerable cases in the main retrieval benchmark. English and French prompts are paired. A stronger evaluation would freeze the methods, collect independent queries including unanswerable ones, admit multiple valid sources and recruit bilingual reviewers to assess both retrieval relevance and factual support.

## Reproduction

Run `python -m evaluation.benchmark` from the repository root for offline replay. To repeat embedding inference with a local model, run `python -m evaluation.collect` followed by `python -m evaluation.benchmark --scores runs/cosines.json --out runs/fresh`. The [project guide](../README.md) distinguishes these two paths. Model revisions, inference backends and floating-point details may affect fresh measurements.
