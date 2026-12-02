# 🔎 04 - GraphRAG Retrieval Patterns

A graph does not answer questions; a retrieval pattern does. "How does X connect to Y?" needs a neighborhood around two entities, "what are my main themes?" needs every community summary, and "list notes nobody links to" needs one exact Cypher query. Picking the pattern per question type is most of GraphRAG's quality.

## 🎯 Objectives
- Choose between local, global, hybrid and Cypher-tool retrieval for a question type.
- Implement local search (vector seeds + bounded expansion) and global map-reduce.
- Fuse vector, graph and keyword results with Reciprocal Rank Fusion.
- Run Text2Cypher safely, and compare Microsoft GraphRAG, LightRAG and `neo4j-graphrag`.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    Q[Question] -->|classify| RT{Router}
    RT -->|entities, 1-3 hops| L[Local: seeds +<br/>bounded expansion]
    RT -->|corpus-wide themes| G[Global: map-reduce<br/>over summaries]
    RT -->|mixed| H[Hybrid: vector +<br/>graph + BM25, RRF]
    RT -->|structure| C[Cypher tools<br/>parameterized]
    L -->|context| A[LLM answer<br/>with citations]
    G -->|partial answers| A
    H -->|context| A
    C -->|rows| A
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class RT,L key
```

> [!info] Estado 2026
> Microsoft GraphRAG (2.x) offers local, global, DRIFT and basic search; its LazyGraphRAG variant defers summarization to query time and indexes at roughly vector-RAG cost. LightRAG (HKU) has `naive`, `local`, `global`, `hybrid` and `mix` modes with incremental updates. `neo4j-graphrag` (official Neo4j package) ships `VectorRetriever`, `VectorCypherRetriever`, `HybridRetriever` and `Text2CypherRetriever`. Check each library's current API before coding against it. Verified: 2026-12.

---

## 1. The family: retrieval patterns
| Pattern | How | Best for |
|---|---|---|
| **Local search** | Vector or entity seeds, expand k hops along typed edges, cap and rerank | "How is X related to Y?", "what do my notes say about X and its prerequisites?" |
| Global search | Map each community summary to a partial answer, reduce the best ones | "What are my main topics?", corpus-wide questions |
| DRIFT (MS GraphRAG) | Start global, then follow up locally with generated sub-questions | Broad questions that need detail |
| Hybrid + RRF | Run vector, graph and BM25 in parallel, fuse ranks | Mixed questions; robust default |
| Cypher tools | Parameterized queries behind named tools | Backlinks, orphans, paths, central notes |
| Text2Cypher | LLM writes Cypher, validated and read-only | Open structural questions no tool covers |

Local search is the workhorse: most questions name at least one entity, and its neighborhood holds the answer.

## 2. Local search: seeds, bounded expansion, rerank
```cypher
CALL db.index.vector.queryNodes('chunk_embedding', 8, $qvec) YIELD node AS c, score
MATCH (c)<-[:HAS_CHUNK]-(seed:Note)
WITH seed, max(score) AS s ORDER BY s DESC LIMIT 4                  // WHY: few strong seeds
OPTIONAL MATCH (seed)-[:LINKS_TO]-(nb:Note)
WITH seed, s, nb ORDER BY nb.pagerank DESC
WITH seed, s, collect(nb)[0..$max_nb] AS nbs                          // WHY: cap neighbors per seed
RETURN seed.path AS seed, s, [n IN nbs | n.path] AS neighbors;
```
Then rerank seeds and neighbors' chunks against the question with a cross-encoder and keep the top N for the prompt.
⚠️ Without the cap, one seed linked to a hub note pulls in hundreds of neighbors and drowns the answer.
💡 Expand along **specific** relationship types (`LINKS_TO`, `PREREQUISITE_OF`), not every edge; tags and folders add breadth, not relevance.
Caso real: P4's B2 configuration is local search over `LINKS_TO` and backlinks, 1 hop, capped and reranked; tags are a measured variant.

## 3. Global search: map-reduce over communities
```python
async def global_search(question, summaries, llm, keep=5):
    partials = await asyncio.gather(*[
        llm.json(f"Answer from this topic summary only, score 0-100 for usefulness.\n"
                 f"Q: {question}\nSummary: {s['summary']}") for s in summaries])   # WHY: map
    best = sorted(partials, key=lambda p: p["score"], reverse=True)[:keep]       # WHY: drop noise
    return await llm.text(f"Combine these partial answers into one, cite topics:\n{best}")  # WHY: reduce
```
⚠️ Global search costs one LLM call per community per question. With hundreds of communities, summarize at a higher level of the hierarchy or pre-filter communities by embedding similarity.

## 4. Hybrid with Reciprocal Rank Fusion
$$\text{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

```python
from collections import defaultdict

def rrf(*rankings: list[str], k: int = 60) -> list[str]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1 / (k + rank)                 # WHY: ranks, not raw scores
    return sorted(scores, key=scores.get, reverse=True)

print(rrf(["a", "b", "c"], ["b", "d"], ["b", "a"]))     # -> ['b', 'a', 'd', 'c']
```
¡Sorpresa! RRF ignores the raw scores on purpose: cosine similarity, BM25 and graph scores live on different scales, and averaging them lets one ranker dominate.

## 5. Cypher tools first, Text2Cypher second
| Check | Why |
|---|---|
| Read-only transaction (`routing_=READ`) | A write clause fails instead of running |
| Reject `CREATE`, `MERGE`, `DELETE`, `SET`, `REMOVE`, `DROP`, `LOAD CSV`, admin procedures | Defense in depth before the database |
| `EXPLAIN` first | Catches syntax errors and unknown labels without running |
| Force `LIMIT` and a timeout | Stops cartesian products and runaway paths |
| Show the schema (labels, types, properties) in the prompt | Fewer invented labels |

```python
import re
FORBIDDEN = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+dbms)\b", re.I)

def safe_cypher(q: str, max_rows: int = 50) -> str:
    if FORBIDDEN.search(q):
        raise ValueError("write or admin clause in generated Cypher")
    return q if re.search(r"\bLIMIT\s+\d+\s*;?\s*$", q, re.I) else f"{q.rstrip(';')} LIMIT {max_rows}"
```
⚠️ The regex is a filter, not a guarantee: the read-only transaction is the real barrier. Use both.
Caso real: P4's MVP only exposes parameterized Cypher tools; Text2Cypher comes later, behind these checks (ADR-4).

## 6. Landscape 2026: GraphRAG frameworks
| Tool | What it is | Use it when |
|---|---|---|
| Microsoft GraphRAG | LLM extracts the whole graph, Leiden communities, local/global/DRIFT | Unstructured corpora with no links; budget for indexing |
| LazyGraphRAG | Cheap index, summarization at query time | Large corpora, unknown question mix |
| LightRAG | Dual-level (entity and theme) retrieval, incremental inserts | Lighter GraphRAG with frequent updates |
| `neo4j-graphrag` | Official retrievers and KG builder on Neo4j | You already own the graph and the schema |
| Own pipeline on Neo4j | Parsed structure + targeted extraction | Corpora that already contain links (wikis, vaults, code) |

---

## 🧠 Cheat Sheet
| Question type | Pattern |
|---|---|
| Names entities, needs 1-3 hops | Local: seeds + capped expansion + rerank |
| Whole-corpus themes | Global: map-reduce over community summaries |
| Broad but needs detail | DRIFT |
| Mixed or unknown | Hybrid, fused with RRF (k = 60) |
| Exact structure (backlinks, orphans, paths) | Parameterized Cypher tool |
| Open structural question | Text2Cypher: read-only, filtered, `EXPLAIN`, `LIMIT`, timeout |

## 🎤 Interview Angle
- **Trade-off:** global search answers corpus-wide questions vector RAG cannot, but costs one LLM call per community; local search is cheap and precise but needs good seeds.
- **30-second answer:** "I route by question type. Local search seeds from the vector index, expands one or two hops along specific relationships with a neighbor cap, and reranks. Global search map-reduces over Leiden community summaries. Mixed questions use vector, graph and BM25 fused with RRF. Structural questions go to parameterized Cypher tools, and Text2Cypher only runs read-only, filtered and limited."

## 🔁 Recall
> [!question]- Why cap neighbors in local search?
> A hub note can pull in hundreds of neighbors and drown the relevant context.

> [!question]- Why does RRF use ranks instead of scores?
> Scores from different retrievers are on different scales; ranks are comparable.

> [!question]- What is the real protection in Text2Cypher?
> The read-only transaction; regex filters, `EXPLAIN` and `LIMIT` are extra layers.

> [!question]- When is an own pipeline better than Microsoft GraphRAG?
> When the corpus already has explicit links, so the graph comes from parsing instead of costly LLM extraction.

## References
- [Microsoft GraphRAG documentation](https://microsoft.github.io/graphrag/)
- [LightRAG on GitHub](https://github.com/HKUDS/LightRAG)
- [neo4j-graphrag Python docs](https://neo4j.com/docs/neo4j-graphrag-python/current/)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/03 - Graph Algorithms for Retrieval|03 Graph Algorithms]] · ➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/05 - Temporal Knowledge Graphs with Graphiti|05 Temporal KGs]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M3
