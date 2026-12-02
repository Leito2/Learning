# 🧮 03 - Graph Algorithms for Retrieval

"What are my main topics?" has no single passage to retrieve; the answer is the shape of the graph. Community detection finds the topics, centrality finds the notes that matter inside them, paths explain how two ideas connect, and similarity proposes links nobody wrote. These algorithms turn a graph into retrieval units an LLM can use.

## 🎯 Objectives
- Project a graph into GDS memory with the right orientation and weights.
- Choose an algorithm family for a retrieval need: communities, centrality, paths or similarity.
- Run Leiden and PageRank, and write community summaries an LLM can map-reduce over.
- Know the cost and reproducibility traps of running these algorithms.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    DB[(Neo4j<br/>Note, LINKS_TO)] -->|gds.graph.project<br/>undirected| P[In-memory projection]
    P -->|Leiden| CM[community id<br/>per note]
    P -->|PageRank| PR[centrality score]
    P -->|node similarity| SIM[link candidates]
    CM -->|top notes by PageRank| SUM[LLM community<br/>summary]
    SUM -->|cached by member hash| GS[Global search<br/>note 04]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class CM,SUM key
```

> [!info] Estado 2026
> Neo4j Graph Data Science (GDS 2.x) runs algorithms on in-memory projections and offers `stream`, `stats`, `mutate` and `write` modes plus `.estimate` for memory. The free Community edition of GDS limits concurrency (4 cores), which is enough for a vault of a few thousand notes. Leiden is the default community algorithm in Microsoft GraphRAG and most GraphRAG stacks, because it guarantees well-connected communities, unlike Louvain. Verified: 2026-12.

---

## 1. Projections: algorithms run on a copy in memory
```cypher
CALL gds.graph.project(
  'notes',
  'Note',                                           // WHY: only Note nodes, no folders or tags
  {LINKS_TO: {orientation: 'UNDIRECTED'}}           // WHY: community detection ignores direction
) YIELD nodeCount, relationshipCount;
```
⚠️ Leiden requires an **undirected** projection; a natural (directed) projection fails or gives a different graph than you intended.
⚠️ The projection is a snapshot: after reindexing the vault, drop it (`CALL gds.graph.drop('notes')`) and project again.
💡 Run `CALL gds.leiden.write.estimate('notes', {writeProperty: 'community'})` first on large graphs: it reports the memory needed before you run out of it.
Caso real: P4's MVP projects only `Note` nodes and `LINKS_TO`, leaving course folders and `MissingNote` out, so communities reflect links, not folder layout.

## 2. The family: algorithm groups for retrieval
| Group | Algorithms | Retrieval use |
|---|---|---|
| **Community detection** | **Leiden**, Louvain, label propagation, weakly connected components | Topics for global search; clustering notes |
| Centrality | PageRank, degree, betweenness | Which notes to show first; which nodes are hubs |
| Paths | Shortest path, Dijkstra, BFS | "How is X connected to Y?" explanations |
| Similarity | Node similarity (Jaccard), KNN on embeddings | Missing-link suggestions, "related notes" |
| Node embeddings | FastRP, node2vec | Graph-aware vectors for ML features |

### Leiden vs Louvain
| | Louvain | **Leiden** |
|---|---|---|
| Idea | Greedy modularity optimization | Louvain plus a refinement step |
| Guarantee | Communities can be badly connected, even split inside | Communities are guaranteed to be connected |
| Hierarchy | Levels | Levels (`includeIntermediateCommunities`) |
| Use it | Legacy pipelines | Default for GraphRAG |

![[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/assets/03-communities.svg|680]]
*Leiden groups densely linked notes; PageRank picks the representative notes that feed each community summary; a bridge note links two topics.*

## 3. Running Leiden and PageRank
```cypher
CALL gds.leiden.write('notes', {
  writeProperty: 'community',
  gamma: 1.0,                                       // WHY: resolution; higher -> more, smaller communities
  includeIntermediateCommunities: false
}) YIELD communityCount, modularity;

CALL gds.pageRank.write('notes', {writeProperty: 'pagerank', dampingFactor: 0.85})
YIELD nodePropertiesWritten;

MATCH (n:Note) WITH n.community AS c, n ORDER BY n.pagerank DESC
WITH c, collect(n.title)[0..5] AS top, count(*) AS size
WHERE size >= 3 RETURN c, size, top ORDER BY size DESC;   // WHY: tiny communities are noise
```
¡Sorpresa! Community algorithms are not fully deterministic under parallel execution: two runs can label communities differently (and number them differently). Never store "community 17" in a cache key; key on the **set of members**.
💡 `gamma` is the knob that matters: tune it until the communities match questions you would ask ("my MLOps notes"), not until modularity peaks.

## 4. Community summaries for global questions
```python
import hashlib

def summarize_communities(driver, llm, max_notes=8):
    rows, _, _ = driver.execute_query(
        "MATCH (n:Note) WITH n.community AS c, n ORDER BY n.pagerank DESC "
        "WITH c, collect({path: n.path, title: n.title})[0..$k] AS top, collect(n.path) AS members "
        "WHERE size(members) >= 3 RETURN c, top, members", k=max_notes)
    out = []
    for r in rows:
        key = hashlib.sha256("|".join(sorted(r["members"])).encode()).hexdigest()[:16]
        cached = cache.get(key)                       # WHY: same members -> same summary, no LLM call
        if cached is None:
            cached = llm.summarize([read_note(t["path"]) for t in r["top"]])   # WHY: top notes only
            cache.set(key, cached)
        out.append({"members_hash": key, "summary": cached, "size": len(r["members"])})
    return out
```
⚠️ Summarizing every note of a large community overflows the context and costs a lot: summarize the top notes by PageRank, or summarize child communities first and then the parent (hierarchy).
Caso real: P4 caches community summaries by the hash of their member set and recomputes them in batch only when membership changes.

## 5. Paths and similarity as tools
```cypher
// Notes that share many neighbors but are not linked: missing-link candidates
CALL gds.nodeSimilarity.stream('notes', {topK: 5, similarityCutoff: 0.3})
YIELD node1, node2, similarity
WITH gds.util.asNode(node1) AS a, gds.util.asNode(node2) AS b, similarity
WHERE NOT (a)-[:LINKS_TO]-(b)
RETURN a.title, b.title, similarity ORDER BY similarity DESC LIMIT 20;
```
| Tool for the agent | Algorithm | Answers |
|---|---|---|
| `central_notes(area)` | PageRank | "Where should I start in this topic?" |
| `connection(a, b)` | Shortest path | "How does X relate to Y in my notes?" |
| `suggest_links(note)` | Node similarity | "Which notes should link here?" |
| `topics()` | Leiden + summaries | "What are my main and weakest themes?" |

---

## 🧠 Cheat Sheet
| Need | Algorithm | Note |
|---|---|---|
| Topics | Leiden (undirected) | Tune `gamma`; drop communities under 3 nodes |
| Important notes | PageRank | Use to pick summary inputs |
| Explain a connection | Shortest path | Bound the length |
| Missing links | Node similarity, Jaccard | Exclude pairs already linked |
| Memory | `.estimate` before `write` | GDS Community: 4 cores |
| Freshness | Drop and re-project after reindex | Projection is a snapshot |
| Cache key | Hash of member set | Never the community id |

## 🎤 Interview Angle
- **Trade-off:** community summaries make global questions answerable, but they cost LLM calls and go stale as the graph changes; caching by member hash pays only for what changed.
- **30-second answer:** "I project the note graph undirected into GDS, run Leiden for topics and PageRank for importance, and summarize each community from its top notes with an LLM, cached by the hash of its members. Paths and node similarity become agent tools: explain a connection, suggest missing links. I tune Leiden's resolution so communities match real questions."

## 🔁 Recall
> [!question]- Why Leiden instead of Louvain?
> Leiden guarantees connected communities thanks to its refinement step; Louvain can return badly connected ones.

> [!question]- Why must the Leiden projection be undirected?
> The algorithm works on undirected graphs; a directed projection fails or changes the result.

> [!question]- Why not cache summaries by community id?
> Ids are not stable between runs; the set of members is.

> [!question]- How do graph algorithms suggest missing links?
> Node similarity finds pairs with many shared neighbors that are not linked yet.

## References
- [Neo4j GDS docs: Leiden](https://neo4j.com/docs/graph-data-science/current/algorithms/leiden/)
- [Traag, Waltman and van Eck 2019: From Louvain to Leiden](https://arxiv.org/abs/1810.08473)
- [Edge et al. 2024: From Local to Global, a GraphRAG approach](https://arxiv.org/abs/2404.16130)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/02 - Building Graphs from Text|02 Building Graphs from Text]] · ➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/04 - GraphRAG Retrieval Patterns|04 Retrieval Patterns]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M3
