# 🛠️ 07 - Bridge to Project: GraphRAG over an Obsidian Vault

P4 `graphrag-research-agents` turns this vault into a knowledge graph: the parser writes notes, folders, tags and wikilinks to Neo4j (M1), a vector baseline sets the bar (M2), local and global GraphRAG try to beat it (M3), and the concept and temporal layers come after the MVP (M4). This note maps the course onto those milestones and lists what the repo must prove.

## 🎯 Objectives
- Map each note of the course to a milestone and a component of P4.
- Know the MVP scope and what is deliberately left for later.
- Have the checklist that closes M1 to M4.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    V[Obsidian vault] -->|parser: wikilinks,<br/>tags, folders| M1[M1 structural<br/>graph + vector index]
    M1 -->|same chunks| M2[M2 B0 vector<br/>baseline]
    M1 -->|Leiden + PageRank| M3[M3 local B2,<br/>global B3]
    M2 -->|pp over B0| EV[Eval on frozen<br/>snapshot]
    M3 -->|pp over B0| EV
    M3 -->|after MVP| M4[M4 concepts,<br/>Graphiti, hybrid]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class M1,M3 key
```

> [!info] Estado 2026
> P4 MVP decisions (2026-11-24): vectors live in Neo4j's vector index (ADR-016) with a multilingual e5 embedding model; retrieval in the MVP is B0 (vector), B2 (local over `LINKS_TO` and backlinks, 1 hop, capped and reranked) and B3 (global over Leiden communities); only parameterized Cypher tools (Text2Cypher later). Graphiti, the concept layer, hybrid RRF, Microsoft GraphRAG and LightRAG come after the MVP. Verified: 2026-12.

---

## 1. Course cheat sheet
| Note | The one idea to carry |
|---|---|
| 01 Modeling and Neo4j | Model from questions; `MERGE` on constrained keys; vector + full-text indexes; parameters only |
| 02 Graphs from text | Parse explicit links first; extract the rest with GLiNER + a schema-bound LLM; resolve entities; keep provenance |
| 03 Graph algorithms | Undirected projection; Leiden for topics, PageRank for importance; summaries cached by member hash |
| 04 Retrieval patterns | Route by question type: local, global, hybrid RRF, Cypher tools; Text2Cypher only read-only |
| 05 Temporal KGs | Valid and transaction time; close facts, never delete; stale note = repeats an expired fact |
| 06 Evaluating | Ground truth from the corpus; one-variable baseline; per-type pp with intervals; report build cost |

## 2. From the course to P4
| Course concept | P4 component | Milestone |
|---|---|---|
| Schema from questions | `Note`, `Folder`, `Tag`, `Section`, `Chunk`, `MissingNote` (+ `Concept`, `Fact`, `Community` later) | M1 |
| Deterministic layer | Obsidian parser: wikilinks with path, alias, heading; embeds; tags | M0-M1 |
| Vector index in Neo4j | e5 multilingual (ONNX) on `Chunk.embedding` | M1 |
| One-variable baseline | B0: same index, chunks, prompt and model, `retrieval_mode=vector` | M2 |
| Local search | B2: `LINKS_TO` + backlinks, 1 hop, neighbor cap, rerank | M3 |
| Global search | B3: Leiden on notes + `LINKS_TO`, summaries cached by member hash | M3 |
| Cypher tools | Backlinks, shortest path, orphans, unresolved links, central notes | M3 |
| Extraction + resolution | GLiNER + `extract` alias of P0; fuzzy match against titles and aliases | M4 |
| Temporal facts | Graphiti with dated facts from PyPI, GitHub and the web | M4, M6 |
| Hidden links, known-source questions | Eval harness on a frozen snapshot outside the public repo | M1-M3, M8 |

⚠️ The evaluation snapshot and question sets stay **outside** the public repo; only the manifest of content hashes, metrics and `gates.yaml` are committed.
💡 Folder nodes are context, not traversal hops: projecting them into Leiden would just rediscover the folder layout.

## 3. Checklist: what M1-M3 must prove (MVP)
- [ ] The parser handles wikilinks with path, alias and heading, embeds and tags; CI tests cover each form.
- [ ] Indexing is idempotent: a second run creates no duplicate nodes (uniqueness constraints on `Note.path`).
- [ ] Unresolved links become `MissingNote` nodes and orphan notes are listed.
- [ ] Indexing freshness is measured (time from saving a note to it being retrievable).
- [ ] B0 is measured first; targets per question type are written as "B0 + X pp" after that.
- [ ] B2 and B3 are reported per question type with paired bootstrap intervals.
- [ ] Recall@10 on hidden links is reported (no target).
- [ ] Global search summaries are cached by member hash and recomputed only when membership changes.
- [ ] Every Cypher tool is parameterized and runs in read mode.

## 4. Checklist: M4 (after the MVP)
- [ ] GLiNER + LLM extraction with a closed relation list and evidence check; precision measured on a labeled sample.
- [ ] Entity resolution against vault titles and aliases, with a gray zone and a never-merge list.
- [ ] Graphiti facts with correct `reference_time`; staleness precision and recall on planted cases plus TorchServe and Bytewax.
- [ ] B4 hybrid (vector + graph + BM25, RRF) measured against B0 and B2.

## 5. Risks and plan B
| Risk | Plan B |
|---|---|
| Neo4j + GDS heavy on 8 GB RAM | Small heap, demo vault of 30-50 notes for the README, full vault after the RAM upgrade |
| Leiden communities mirror folders | Exclude folder nodes; tune `gamma`; report agreement with folders as a finding |
| Global search too slow or costly | Higher hierarchy level, or pre-filter communities by embedding similarity |
| Microsoft GraphRAG indexing too costly | Run it on one vault area only (M8), report build cost next to quality |

## 🎤 Interview Angle
- **Trade-off:** building the graph from the vault's own wikilinks makes the MVP cheap and exact, but it only knows what the author linked; the extracted concept layer adds recall later at a measured cost.
- **30-second answer:** "P4 parses my Obsidian vault into Neo4j: notes, tags and wikilinks, with chunk embeddings in Neo4j's vector index. A vector baseline with the same chunks, model and prompt sets the bar; local search expands one hop along links and global search map-reduces over Leiden community summaries. I report each question type in points over the baseline on a frozen snapshot, and the concept and temporal layers come after the MVP."

## 🔁 Recall
> [!question]- Why does P4's MVP skip LLM extraction?
> The vault's wikilinks already form an exact, free graph; extraction is added later and measured separately.

> [!question]- What makes B0 a fair baseline?
> Same index, chunks, embeddings, prompt and model; only `retrieval_mode` changes.

> [!question]- Why keep the evaluation snapshot outside the repo?
> The repo is public and the vault is private; only hashes, metrics and gates are committed.

> [!question]- Why are folder nodes left out of the Leiden projection?
> They would make communities copy the folder layout instead of revealing topics from the links.

## References
- P4 `graphrag-research-agents/PLAN.md` sections 4, 9 and 13 (schema, evaluation, milestones and MVP)
- [Neo4j GDS docs: Leiden](https://neo4j.com/docs/graph-data-science/current/algorithms/leiden/)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/06 - Evaluating GraphRAG|06 Evaluating GraphRAG]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M1-M4
