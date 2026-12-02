# 🧪 02 - Building Graphs from Text

Most knowledge graphs fail before the first query: "PyTorch", "pytorch" and "Torch" become three nodes, an LLM invents a relation nobody wrote, and nobody can tell which edges came from where. Building a graph from text is extraction plus resolution plus provenance, and the cheapest edges are the ones you do not have to extract at all.

## 🎯 Objectives
- Separate the deterministic layer (parsed, exact) from the extracted layer (inferred, noisy).
- Extract entities with GLiNER and relations with an LLM constrained to a schema.
- Resolve mentions to canonical entities with normalization, fuzzy matching and a gray zone.
- Store provenance and measure extraction precision on a labeled sample.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    MD[Markdown notes] -->|parser: wikilinks, tags| DL[Deterministic layer]
    MD -->|chunks| GL[GLiNER<br/>entity spans]
    GL -->|mentions| ER[Entity resolution]
    ER -->|canonical concepts| LLM[LLM relations<br/>schema-constrained]
    LLM -->|edges + evidence| XL[Extracted layer]
    DL -->|exact edges| KG[(Neo4j)]
    XL -->|edges with confidence| KG
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class DL,ER key
```

> [!info] Estado 2026
> GLiNER (zero-shot NER with a small bidirectional encoder, multilingual checkpoints such as `gliner_multi-v2.1`) runs on CPU and labels any entity type you name at inference time. LLM extraction with structured output (JSON schema / Pydantic) is the norm for relations; `neo4j-graphrag`'s `SimpleKGPipeline` and LangChain's `LLMGraphTransformer` wrap it. Fuzzy matching with `rapidfuzz` is the usual first step of entity resolution. Verified: 2026-12.

---

## 1. Two layers: parse first, extract second
| Layer | Source | Precision | Cost | Examples |
|---|---|---|---|---|
| **Deterministic** | Parser over explicit structure | ~100% | Free | Wikilinks, tags, folders, headings, frontmatter aliases |
| Extracted | NER + relation extraction | Measured, never perfect | CPU or LLM calls | `Concept`, `PREREQUISITE_OF`, `ALTERNATIVE_TO` |

¡Sorpresa! In a curated corpus such as an Obsidian vault, the author already wrote the most valuable edges (wikilinks). Extracting them again with an LLM costs money and adds errors.
Caso real: P4 builds its MVP only on the deterministic layer (ADR-1) and adds the extracted concept layer later (M4), measured separately.

## 2. The family: ways to extract entities and relations
| Method | What it does | Use it when |
|---|---|---|
| Rules and parsers | Regex, Markdown AST, frontmatter | The structure is explicit |
| spaCy NER | Fixed entity types (PERSON, ORG...) | Standard types in well-formed text |
| **GLiNER** | Zero-shot NER: you name the types at inference | Domain types (technology, algorithm, metric) on CPU, no training |
| LLM with structured output | Entities and relations as JSON that matches a schema | Relations and nuanced types; costs tokens |
| KG pipelines (`SimpleKGPipeline`, `LLMGraphTransformer`) | Chunk, extract, resolve and write in one tool | Fast prototypes; less control over each step |

GLiNER finds **spans** fast and cheaply; the LLM is then asked only about relations **between those spans**, which keeps prompts small and output bounded.

```python
from gliner import GLiNER

model = GLiNER.from_pretrained("urchade/gliner_multi-v2.1")       # WHY: multilingual, CPU-friendly
text = "Triton serves ONNX models; it replaced TorchServe in our stack."
ents = model.predict_entities(text, ["technology", "model format", "algorithm"], threshold=0.5)
print([(e["text"], e["label"]) for e in ents])
# e.g. -> [('Triton', 'technology'), ('ONNX', 'model format'), ('TorchServe', 'technology')]
```
💡 Tune `threshold` on a labeled sample: lower finds more mentions and more noise.

## 3. Relations with a schema the LLM cannot escape
```python
from typing import Literal
from pydantic import BaseModel, Field

class Relation(BaseModel):
    source: str                                  # WHY: must be one of the extracted entities
    type: Literal["PREREQUISITE_OF", "ALTERNATIVE_TO", "PART_OF", "REPLACES"]
    target: str
    evidence: str = Field(max_length=200)        # WHY: the sentence that supports it
    confidence: float = Field(ge=0, le=1)

class Relations(BaseModel):
    items: list[Relation]

# prompt: "Only use these entities: {ents}. Only these types. Quote the evidence."
# response = client.chat(..., response_format=Relations, temperature=0)
# then drop any relation whose source/target is not in ents or whose evidence is not in the chunk
```
❌ "Extract all relationships from this text" with free-form types: you get `IS_RELATED_TO`, `USES`, `UTILIZES` and `WORKS_WITH` for the same idea.
✅ A closed list of types, entities fixed in advance, quoted evidence, and a check that the evidence appears verbatim in the chunk.
⚠️ The evidence check catches hallucinated relations cheaply: if the quoted sentence is not in the source text, discard the edge.

## 4. Entity resolution: one thing, one node
```python
import unicodedata
from rapidfuzz import fuzz, process

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace("-", " ").split())     # WHY: "Vertex-AI " == "vertex ai"

def resolve(mention: str, canon: dict[str, str]) -> tuple[str | None, str]:
    key = norm(mention)
    if key in canon:                                          # exact alias hit (titles + aliases)
        return canon[key], "exact"
    match, score, _ = process.extractOne(key, canon.keys(), scorer=fuzz.token_sort_ratio)
    if score >= 95:
        return canon[match], "fuzzy"
    if score >= 85:
        return canon[match], "gray"                           # WHY: ask the LLM to confirm
    return None, "new"                                        # WHY: create a new Concept node
```
| Zone | Action |
|---|---|
| Exact alias | Link to the canonical node |
| Fuzzy ≥ 95 | Link, log the merge |
| Gray (85-95) | LLM or human confirms ("Is `Torch` the same as `PyTorch` here?") |
| Below 85 | New entity |

¡Sorpresa! Fuzzy matching scores look-alikes with different meanings high: `gemma 3` vs `gemma 4` scores about 86, inside the gray zone, and a lower threshold would merge them. Keep version numbers and known pairs in a "never merge" list.
Caso real: P4 resolves concepts against the vault's own titles and frontmatter aliases first, so most mentions land on an existing note without any LLM call.

## 5. Provenance and quality
Every extracted edge stores where it came from, so it can be audited, filtered or rebuilt.

```cypher
MERGE (a:Concept {name: $src}) MERGE (b:Concept {name: $dst})
MERGE (a)-[r:PREREQUISITE_OF]->(b)
SET r.chunk_id = $chunk_id, r.evidence = $evidence,
    r.confidence = $conf, r.extractor = "gliner-v2.1+llm-v3";   // WHY: rebuild by extractor version
```
| Measure | How |
|---|---|
| Entity precision | Label 100-200 extracted entities: correct or not |
| Relation precision | Label a stratified sample per relation type |
| Resolution errors | Count wrong merges and missed merges in the sample |
| Cost | LLM tokens per 1,000 chunks |

---

## 🧠 Cheat Sheet
| Step | Rule |
|---|---|
| Structure | Parse explicit links first; never re-extract them |
| Entities | GLiNER with domain labels, threshold tuned on a sample |
| Relations | LLM, closed type list, fixed entities, quoted evidence, temperature 0 |
| Hallucination check | Evidence must appear verbatim in the chunk |
| Resolution | Normalize → alias table → fuzzy → gray zone → new |
| Never merge | Versions and known look-alikes |
| Provenance | `chunk_id`, evidence, confidence, extractor version on each edge |
| Quality | Precision per type on a labeled sample |

## 🎤 Interview Angle
- **Trade-off:** LLM extraction finds relations nobody wrote down, but it is costly, noisy and drifts with model versions; parsed structure is free and exact but only covers what the author linked.
- **30-second answer:** "I build the graph in two layers: a deterministic one from the parser, which is exact and free, and an extracted one where GLiNER finds entities on CPU and an LLM proposes relations only between those entities, from a closed type list, with quoted evidence I verify. Mentions go through normalization, alias lookup and fuzzy matching with a gray zone for the LLM, and every extracted edge keeps its source chunk and extractor version."

## 🔁 Recall
> [!question]- Why build the deterministic layer before extracting anything?
> It is exact and free, and in curated corpora it already holds the most valuable edges.

> [!question]- How do you catch a hallucinated relation cheaply?
> Require a quoted evidence sentence and drop the edge if that sentence is not in the source chunk.

> [!question]- What is the gray zone in entity resolution?
> Fuzzy scores close to the threshold, where an LLM or a human confirms the merge.

> [!question]- Why store the extractor version on each edge?
> To audit, filter or rebuild exactly the edges a given model and prompt produced.

## References
- [GLiNER on GitHub](https://github.com/urchade/GLiNER)
- [neo4j-graphrag docs: Knowledge graph builder](https://neo4j.com/docs/neo4j-graphrag-python/current/user_guide_kg_builder.html)
- [rapidfuzz documentation](https://rapidfuzz.github.io/RapidFuzz/)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/01 - Knowledge Graph Modeling and Neo4j|01 Modeling and Neo4j]] · ➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/03 - Graph Algorithms for Retrieval|03 Graph Algorithms]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M4
