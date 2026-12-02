# 🕸️ 00 - Welcome to GraphRAG and Knowledge Graph Engineering

Vector RAG finds passages that look like the question; it cannot follow "A depends on B, which replaced C" across three notes, and it cannot answer "what are my main topics?". A knowledge graph stores those connections explicitly, and GraphRAG retrieves through them. An Obsidian vault is already a graph: every wikilink is an edge.

## 🎯 Objectives
- Explain when graph retrieval beats vector retrieval, and when it does not.
- Model, build and query a knowledge graph in Neo4j.
- Use graph algorithms (communities, centrality, paths) to retrieve and summarize.
- Evaluate GraphRAG against a vector baseline with known ground truth.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    N1[01 Modeling<br/>and Neo4j] -->|schema| N2[02 Graphs<br/>from text]
    N2 -->|nodes and edges| N3[03 Graph<br/>algorithms]
    N3 -->|communities, paths| N4[04 Retrieval<br/>patterns]
    N2 -->|facts over time| N5[05 Temporal KGs<br/>Graphiti]
    N4 -->|measure| N6[06 Evaluating<br/>GraphRAG]
    N5 -->|measure| N6
    N6 -->|apply| N7[07 Bridge:<br/>P4 vault GraphRAG]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class N4,N7 key
```

> [!info] Estado 2026
> Neo4j moved to calendar versions (2025.x) and ships a native vector index; the Graph Data Science (GDS) library provides Leiden, PageRank and path algorithms. Microsoft GraphRAG (2.x) added DRIFT search, and LazyGraphRAG (late 2024) cut indexing cost to near vector-RAG levels. LightRAG (HKU) and `neo4j-graphrag` are the common open alternatives; Graphiti (Zep) handles facts that change over time. Verified: 2026-12.

## 🧭 The family: ways to retrieve context
| Approach | Finds | Weak at |
|---|---|---|
| Keyword (BM25) | Exact terms, names, codes | Synonyms, paraphrase |
| Vector RAG | Passages similar in meaning | Multi-hop links, "whole corpus" questions |
| **GraphRAG** | Paths between entities, neighborhoods, community summaries | Building and keeping the graph correct costs effort |
| Hybrid (vector + graph + BM25) | Mixed questions, fused with RRF | More moving parts to tune |

## 📖 Glossary
| Term | Meaning |
|------|---------|
| **Knowledge graph (KG)** | Entities (nodes) and typed relations (edges) with properties |
| **Property graph** | Nodes and relationships that carry key-value properties (Neo4j's model) |
| **RDF** | Graph of subject-predicate-object triples with global URIs |
| **Cypher** | Neo4j's declarative graph query language |
| **Entity resolution** | Deciding that two mentions are the same real thing |
| **Community** | A group of densely connected nodes (found with Leiden or Louvain) |
| **Community summary** | An LLM-written summary of one community, used for global questions |
| **Local search** | Start from matched entities and expand their neighborhood |
| **Global search** | Map-reduce over community summaries |
| **Text2Cypher** | An LLM writes a Cypher query from a question |
| **Bi-temporal fact** | A fact with when it was true and when the system learned it |
| **Multi-hop question** | A question whose answer needs two or more linked sources |
| **RRF** | Reciprocal Rank Fusion: merges ranked lists by rank, not score |

## 🗺️ The course
| # | Note | You will learn |
|---|------|----------------|
| 01 | Knowledge Graph Modeling and Neo4j | Property graph vs RDF, modeling, Cypher, constraints, vector index |
| 02 | Building Graphs from Text | GLiNER + LLM extraction, entity resolution, deterministic vs extracted layers |
| 03 | Graph Algorithms for Retrieval | GDS projections, Leiden, PageRank, shortest paths, community summaries |
| 04 | GraphRAG Retrieval Patterns | Local vs global, hybrid RRF, safe Cypher; MS GraphRAG, LightRAG, neo4j-graphrag |
| 05 | Temporal Knowledge Graphs with Graphiti | Facts with validity, incremental updates, stale-information detection |
| 06 | Evaluating GraphRAG | Hidden links, multi-hop sets with known sources, vector baselines, build cost |
| 07 | Bridge to Project: GraphRAG over an Obsidian Vault | Cheat sheet and checklist for P4 M1-M4 |

Related: [[06 - Large Language Models/13 - vLLM and Advanced RAG/04 - GraphRAG and Knowledge Graph-Enhanced RAG|GraphRAG overview]] (the short version this course expands) · [[08 - NLP Avanzado/17 - NLP Aplicado e Industria/03 - Extraccion de Informacion y Grafos de Conocimiento|Information extraction]].

🛠️ **Applied in:** P4 `graphrag-research-agents`, milestones M1-M4: the vault parser builds a structural graph in Neo4j, Leiden communities power global search, and the concept and temporal layers come after the MVP.

➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/01 - Knowledge Graph Modeling and Neo4j|01 Knowledge Graph Modeling and Neo4j]]
