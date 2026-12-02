# ⏳ 05 - Temporal Knowledge Graphs with Graphiti

"TorchServe is the standard way to serve PyTorch" was true in 2022 and false after its archive in August 2025. A graph that overwrites facts loses the history; a graph that only appends returns both answers. A temporal knowledge graph stores **when** each fact was true and **when** you learned it, so it can answer "as of today" and flag notes that still repeat an expired fact.

## 🎯 Objectives
- Explain bi-temporal facts: valid time vs transaction time.
- Choose how to model time in a graph for a given question.
- Ingest episodes into Graphiti and query current and past facts.
- Detect stale notes by comparing their claims with facts that have expired.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    EP[Episodes: PyPI, GitHub,<br/>release notes, web] -->|add_episode| GR[Graphiti]
    GR -->|extract + dedupe| E[Entity nodes]
    GR -->|new fact contradicts old| INV[Set invalid_at<br/>on old edge]
    E -->|edges with valid_at, invalid_at| KG[(Neo4j)]
    INV -->|history kept| KG
    NOTE[Vault note claims] -->|compare as of today| ST[Stale-note report]
    KG -->|current facts| ST
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class INV,ST key
```

> [!info] Estado 2026
> Graphiti (open source, by Zep) builds bi-temporal knowledge graphs incrementally from "episodes" (text, JSON or messages), uses an LLM with structured output to extract entities and facts, invalidates contradicted facts instead of deleting them, and searches with semantic, keyword and graph-distance signals. It supports Neo4j and other graph backends (FalkorDB, Kuzu, Neptune). Check the current `graphiti_core` API before coding: it has changed between releases. Verified: 2026-12.

---

## 1. Two clocks: valid time and transaction time
| Time | Question it answers | Graphiti fields |
|---|---|---|
| **Valid time** (event time) | When was this true in the world? | `valid_at`, `invalid_at` |
| **Transaction time** (system time) | When did we record it, and when did we stop believing it? | `created_at`, `expired_at` |

With both clocks you can ask "what was true on 2025-06-01?" (valid time) and "what did the system believe last week?" (transaction time), which is how you debug an answer the agent gave in the past.

![[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/assets/05-bitemporal.svg|680]]
*The old fact is not deleted: it gets an `invalid_at`. A note written in 2024 that still states it after August 2025 is stale.*

## 2. The family: ways to model time in a graph
| Approach | How | Use it when |
|---|---|---|
| Overwrite | Update the property in place | History does not matter |
| Snapshots | One graph copy per date or release | Comparing whole versions, rarely queried |
| Timestamp properties | `updated_at` on nodes | "When did this change last?" only |
| **Bi-temporal edges** | `valid_at`, `invalid_at`, `created_at`, `expired_at` on each fact | Facts that change, audits, "as of" queries, staleness detection |
| Event log + projection | Append events, rebuild state | Event-sourced systems |

¡Sorpresa! Deleting a superseded fact feels clean but destroys the evidence that a note is stale: you can only flag "this note says X, which stopped being true on D" if X and D are still in the graph.

## 3. Ingesting episodes with Graphiti
```python
import asyncio
from datetime import datetime, timezone
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType

async def main():
    g = Graphiti("bolt://localhost:7687", "neo4j", NEO4J_PASSWORD)
    await g.build_indices_and_constraints()                    # WHY: once per database
    await g.add_episode(
        name="torchserve-status-2025-08",
        episode_body="The TorchServe repository was archived in August 2025 "
                     "and is no longer maintained.",
        source=EpisodeType.text,
        source_description="GitHub repository status",
        reference_time=datetime(2025, 8, 7, tzinfo=timezone.utc),  # WHY: when it happened, not now
    )
    for edge in await g.search("Is TorchServe maintained?"):
        print(edge.fact, edge.valid_at, edge.invalid_at)        # WHY: facts carry their validity
    await g.close()

asyncio.run(main())
```
⚠️ `reference_time` is the valid time of the episode. Ingesting old release notes with "now" as the reference time makes every historical fact look recent.
💡 Feed Graphiti small, dated episodes (one release note, one repo status) rather than whole documents: contradictions are detected per fact, and smaller episodes give cleaner extractions and cheaper LLM calls.
Caso real: P4 feeds Graphiti with dated facts from PyPI, GitHub and the web (versions, deprecations, archives), not with the vault notes themselves.

## 4. The same idea in plain Cypher
If you do not need Graphiti's extraction, the model is small enough to own.

```cypher
// Supersede: close the old fact, open the new one (never delete)
MATCH (t:Concept {name: 'TorchServe'})-[old:HAS_FACT]->(f:Fact {key: 'status'})
WHERE old.invalid_at IS NULL
SET old.invalid_at = datetime('2025-08-07'), old.expired_at = datetime()
CREATE (t)-[:HAS_FACT {valid_at: datetime('2025-08-07'), created_at: datetime()}]
       ->(:Fact {key: 'status', value: 'archived'});

// As-of query: what was true on a given date?
MATCH (t:Concept {name: $name})-[r:HAS_FACT]->(f:Fact)
WHERE r.valid_at <= $date AND (r.invalid_at IS NULL OR r.invalid_at > $date)
RETURN f.key, f.value;
```

## 5. Detecting stale notes
| Step | How |
|---|---|
| 1. Extract claims from notes | Concept + key + value, with the note's last edit date |
| 2. Find the matching fact history | Same concept and key in the temporal graph |
| 3. Flag | The note's value matches a fact whose `invalid_at` is before today |
| 4. Report | Note, claim, current value, date it changed, source of the new fact |

```python
def is_stale(claim_value, facts, today):
    current = [f for f in facts if f["invalid_at"] is None or f["invalid_at"] > today]
    expired = [f for f in facts if f["invalid_at"] and f["invalid_at"] <= today]
    return any(f["value"] == claim_value for f in expired) and \
           not any(f["value"] == claim_value for f in current)        # WHY: old truth, not current
```
⚠️ Measure precision and recall on **planted** stale facts plus known real cases; without ground truth, a staleness detector's output is just a list.
Caso real: P4's `staleness-audit` mode reports notes that still recommend TorchServe or Bytewax, and its evaluation plants outdated versions in a frozen copy of the vault.

---

## 🧠 Cheat Sheet
| Need | Use |
|---|---|
| History of a fact | Bi-temporal edge: `valid_at`/`invalid_at` + `created_at`/`expired_at` |
| New fact contradicts old | Set `invalid_at` on the old one; never delete |
| "What was true on D?" | `valid_at <= D < invalid_at` |
| "What did we believe on D?" | Same filter on `created_at`/`expired_at` |
| Automatic extraction and invalidation | Graphiti `add_episode` with a correct `reference_time` |
| Small, owned model | Plain Cypher `HAS_FACT` edges |
| Stale notes | Note claim equals an expired fact and no current fact |

## 🎤 Interview Angle
- **Trade-off:** temporal facts keep history and enable "as of" questions, but every query needs a time filter and extraction errors now live forever unless you can invalidate them too.
- **30-second answer:** "I store facts on edges with valid time and transaction time. When a new fact contradicts an old one, I close the old one with `invalid_at` instead of deleting it. Graphiti does that from dated episodes with an LLM; for a small model I write the same thing in Cypher. Then a note is stale when it repeats a fact that expired before today, and I measure that detector on planted cases."

## 🔁 Recall
> [!question]- Valid time vs transaction time?
> Valid time is when a fact was true in the world; transaction time is when the system recorded it and when it stopped believing it.

> [!question]- Why close facts instead of deleting them?
> History is the evidence for "as of" answers and for flagging notes that repeat an old truth.

> [!question]- What goes wrong if `reference_time` is always "now"?
> Old events look recent, so the validity intervals are wrong.

> [!question]- When is a note stale?
> When it repeats a fact whose `invalid_at` is before today and no current fact supports it.

## References
- [Graphiti on GitHub (getzep/graphiti)](https://github.com/getzep/graphiti)
- [Rasmussen et al. 2025: Zep, a temporal knowledge graph architecture for agent memory](https://arxiv.org/abs/2501.13956)
- [Neo4j docs: Temporal values in Cypher](https://neo4j.com/docs/cypher-manual/current/values-and-types/temporal/)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/04 - GraphRAG Retrieval Patterns|04 Retrieval Patterns]] · ➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/06 - Evaluating GraphRAG|06 Evaluating GraphRAG]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M4, M6
