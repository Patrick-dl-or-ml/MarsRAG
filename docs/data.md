# Data card

[Project](../README.md) · [Experiment](report.md)

## Materials

[Forty Chinese notes](../frontend/samples/) describe Mars exploration. They are short project summaries based on public NASA and Jet Propulsion Laboratory materials. Each text ends with its source URL. The corpus preserves time-specific mission reports as course materials, without ongoing updates or independent verification of every claim.

| Prefix | Subject | Notes | Example source |
| --- | --- | ---: | --- |
| C | Communications and orbital relays | 12 | [Mars Relay Network](https://science.nasa.gov/mars/mars-relay-network/) |
| M | Missions, hardware and incidents | 16 | [Perseverance components](https://science.nasa.gov/mission/mars-2020-perseverance/rover-components/) |
| S | Science instruments and observations | 12 | [Curiosity science instruments](https://science.nasa.gov/mission/msl-curiosity/science-instruments/) |

[English titles and French summaries](../frontend/notes.js) are display aids written for this edition. The underlying experiment uses Chinese text only. No photographs, agency logos, third-party model weights or credentials are included. Source links imply no endorsement by the agencies.

## Query construction

The first three characters of a query ID identify its one labeled document. The final character records the type of question. For example, C02F asks in French about a one-way radio signal and points to C02.

| Suffix | Language and form | Count |
| --- | --- | ---: |
| T | Chinese technical wording | 40 |
| P | Conversational Chinese | 40 |
| D | Chinese factual detail | 40 |
| E | English | 40 |
| F | French | 40 |

The [original questions](../evaluation/data/queries.csv) were written for the course evaluation. The [French set](../evaluation/data/french.csv) adapts the English prompts. The French questions and accompanying summaries were drafted with AI assistance and have no independent bilingual adjudication. Questions are constructed from known texts. They do not represent spontaneous user traffic. Alternatives may also be relevant, but the scoring rule recognizes just one target.

## Replay files

- [Cosine matrix](../evaluation/data/cosines.json) contains 200 × 40 similarity scores, model name, model digest, embedding dimension and input hash. No vector index, credentials or network endpoints are needed for replay.
- [Earlier RAGFlow rankings](../evaluation/data/ragflow.jsonl) contain 480 scoped searches. Each line stores a query ID, keyword weight and ordered document IDs. This extract excludes server configuration, chat logs and session identifiers.
- [Results](../evaluation/results/) contain summary metrics and the rank of each target for each method. Rank zero means the method returned no matching target. A rank above five remains available for diagnosis, but earns zero at the cutoff.

## Reuse

The [MIT license](../LICENSE) covers the original software and its documentation. The linked agency materials and third-party models are outside that grant. No separate license is asserted here for the mission corpus and benchmark data. Check the original sources and applicable terms before redistributing those materials.
