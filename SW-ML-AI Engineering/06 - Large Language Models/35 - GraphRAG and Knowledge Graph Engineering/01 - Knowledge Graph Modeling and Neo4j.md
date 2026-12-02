# 🧱 01 - Knowledge Graph Modeling and Neo4j

A graph is only as useful as the questions its schema can answer cheaply. Model "note links to note" as a relationship and "which notes connect X and Y?" is a one-line path query; bury the links in a text property and no index can save you.

## 🎯 Objectives
- Choose between a property graph and RDF for a GraphRAG project.
- Model nodes, relationships and properties from the questions you need to answer.
- Write idempotent Cypher loads and the queries GraphRAG uses most.
- Add constraints, full-text and vector indexes, and query them from Python safely.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    N[Note] -->|LINKS_TO alias, heading| N2[Note]
    N -->|IN_FOLDER| F[Folder]
    N -->|TAGGED| T[Tag]
    N -->|HAS_CHUNK| C[Chunk<br/>embedding]
    C -->|MENTIONS| K[Concept]
    K -->|PREREQUISITE_OF| K2[Concept]
    VI[(vector index)] -->|top-k chunks| C
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class N,C key
```

> [!info] Estado 2026
> Neo4j uses calendar versions (2025.x and later); Community Edition is free under GPLv3 and includes native vector indexes, full-text indexes and the Cypher 5 / Cypher 25 language selection. Fine-grained role-based access (read-only users) is an Enterprise feature; on Community, use read-mode transactions instead. The official Python driver is `neo4j` (5.x/6.x line, `execute_query` API). Verified: 2026-12.

---

## 1. The family: ways to store connected data
| Model | What it is | Use it when |
|---|---|---|
| **Property graph (Neo4j, Memgraph, FalkorDB)** | Labeled nodes and typed relationships, both with properties | Application graphs, GraphRAG, path and neighborhood queries |
| RDF triple store (SPARQL) | Subject-predicate-object triples with global URIs and ontologies | Linked open data, strict semantics, merging public vocabularies |
| Relational with join tables | Rows and foreign keys | Few hops, fixed shapes; deep joins get slow and verbose |
| Document store | Nested JSON per entity | Data read as whole documents, rarely traversed |

A property graph stores the edge's own data on the edge (`alias`, `heading` of a wikilink), which RDF needs extra reification to express. That is why most GraphRAG stacks use one.

## 2. Modeling from questions
| Rule | Example |
|---|---|
| Nouns become nodes, verbs become relationships | `(:Note)-[:LINKS_TO]->(:Note)` |
| A thing you filter or traverse to is a node; a value you only read is a property | `Tag` is a node (shared by many notes); `mtime` is a property |
| Relationship types are specific verbs, in UPPER_SNAKE | `PREREQUISITE_OF`, not `RELATED` everywhere |
| Data about the link lives on the link | `LINKS_TO {alias, heading}` |
| Unresolved targets get their own label | `(:MissingNote {title})` keeps broken links queryable |

⚠️ **Super nodes:** a tag such as `#ml` on 900 notes turns every 2-hop expansion through it into 900 neighbors. Cap neighbors per hop, or leave very common nodes out of traversals.
Caso real: P4 models the vault as `Note`, `Folder`, `Tag`, `Section`, `Chunk`, `Concept` and `MissingNote`, and treats folder nodes as context, not as traversal hops.

## 3. Cypher: idempotent loads
```cypher
// $rows: [{path, title, hash, links: [{target, alias, heading}]}]
UNWIND $rows AS row
MERGE (n:Note {path: row.path})                       // WHY: MERGE on the unique key only
SET n.title = row.title, n.hash = row.hash
WITH n, row
UNWIND row.links AS l
MERGE (t:Note {path: l.target})                       // WHY: create the target if it is new
MERGE (n)-[r:LINKS_TO]->(t)                           // WHY: then the relationship, between bound nodes
SET r.alias = l.alias, r.heading = l.heading;
```
❌ `MERGE (a:Note {path: $p})-[:LINKS_TO]->(b:Note {path: $q})` in one pattern: if the full pattern does not exist, Neo4j creates **all** of it, including duplicate `Note` nodes.
✅ `MERGE` each node on its key, then `MERGE` the relationship between the bound variables.
💡 Send rows in batches of a few thousand with `UNWIND $rows`; one query per note is hundreds of times slower.

## 4. Cypher: the queries GraphRAG uses
```cypher
// Backlinks: who links to this note?
MATCH (src:Note)-[:LINKS_TO]->(:Note {path: $path}) RETURN src.title LIMIT 50;

// Neighborhood up to 2 hops, capped
MATCH (n:Note {path: $path})-[:LINKS_TO*1..2]-(m:Note)
RETURN DISTINCT m.path LIMIT 25;

// How are two notes connected?
MATCH p = shortestPath((a:Note {path: $a})-[:LINKS_TO*..6]-(b:Note {path: $b}))
RETURN [x IN nodes(p) | x.title] AS chain;
```
¡Sorpresa! A variable-length pattern without an upper bound (`*`) on a dense graph can explore millions of paths. Always bound it (`*1..2`) and add `LIMIT`.

## 5. Constraints and indexes
```cypher
CREATE CONSTRAINT note_path IF NOT EXISTS
FOR (n:Note) REQUIRE n.path IS UNIQUE;                // WHY: makes MERGE safe and fast

CREATE FULLTEXT INDEX note_title IF NOT EXISTS
FOR (n:Note) ON EACH [n.title, n.aliases];             // WHY: fuzzy title lookup for entity linking

CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS
FOR (c:Chunk) ON c.embedding
OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}};

CALL db.index.vector.queryNodes('chunk_embedding', 10, $query_vector)
YIELD node, score RETURN node.text, score;            // WHY: vector seeds for local search
```
| Index | Answers |
|---|---|
| Uniqueness constraint | Exact key lookup; prevents duplicates |
| Range index | Equality and range filters on properties |
| Full-text | Fuzzy and multi-word text search (Lucene) |
| Vector | Approximate nearest neighbors on embeddings |

Caso real: in P4's MVP the chunk embeddings live in Neo4j's vector index, so one database answers both "similar chunks" and "their linked notes".

## 6. Python: parameters and read mode
```python
from neo4j import GraphDatabase, RoutingControl

driver = GraphDatabase.driver("neo4j://localhost:7687", auth=("neo4j", NEO4J_PASSWORD))
records, _, _ = driver.execute_query(
    "MATCH (src:Note)-[:LINKS_TO]->(:Note {path: $path}) RETURN src.title AS title LIMIT 50",
    path="06 - Large Language Models/35 - GraphRAG/00 - Welcome.md",   # WHY: parameter, never f-string
    routing_=RoutingControl.READ,                       # WHY: read transaction; writes raise an error
)
print([r["title"] for r in records])
```
⚠️ Never build Cypher with string formatting from user or LLM input: it is injection. Pass values as parameters; labels and relationship types cannot be parameters, so check them against an allow-list.

---

## 🧠 Cheat Sheet
| Need | Use |
|---|---|
| GraphRAG store | Property graph (Neo4j) |
| Load | `UNWIND $rows` + `MERGE` on unique keys, then relationships |
| Duplicates | Uniqueness constraint on the key |
| Neighborhood | `-[:REL*1..2]-` with `LIMIT` |
| Connection between two nodes | `shortestPath(...*..6)` |
| Fuzzy names | Full-text index |
| Semantic seeds | Vector index + `db.index.vector.queryNodes` |
| Safety | Parameters, allow-listed labels, read-mode routing |
| Super nodes | Cap neighbors or skip them in traversals |

## 🎤 Interview Angle
- **Trade-off:** a property graph makes paths and neighborhoods cheap but needs a deliberate schema; a generic `RELATED_TO` everywhere is easy to load and useless to query.
- **30-second answer:** "I model from the questions: things I traverse to are nodes, link metadata lives on relationships, and broken links get their own label. Loads are idempotent `UNWIND` + `MERGE` on constrained keys. I add full-text for entity linking and a vector index for semantic seeds, and every query is parameterized and runs in read mode."

## 🔁 Recall
> [!question]- Why `MERGE` nodes separately before the relationship?
> `MERGE` on a whole pattern creates the whole pattern when any part is missing, which duplicates nodes.

> [!question]- What is a super node, and why does it hurt GraphRAG?
> A node with a huge degree; expansions through it explode into hundreds of irrelevant neighbors.

> [!question]- Which index finds similar chunks, and which finds a note by a misspelled title?
> The vector index for chunks; the full-text index for titles.

> [!question]- Why can't labels be passed as Cypher parameters, and what do you do?
> Parameters only carry values; validate labels and types against an allow-list before building the query.

## References
- [Neo4j docs: Cypher manual](https://neo4j.com/docs/cypher-manual/current/)
- [Neo4j docs: Vector indexes](https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/)
- [Neo4j Python driver manual](https://neo4j.com/docs/python-manual/current/)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|00 Welcome]] · ➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/02 - Building Graphs from Text|02 Building Graphs from Text]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M1
