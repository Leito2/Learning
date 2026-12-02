# 📏 06 - Evaluating GraphRAG

"GraphRAG is better" is a claim with three hidden variables: better on which questions, compared with which vector baseline, and at what indexing cost. Without ground truth you cannot tell a real multi-hop gain from a judge that likes longer answers. A graph corpus gives you a gift: you can build the ground truth from its own links.

## 🎯 Objectives
- Build evaluation sets with known answers from the corpus itself.
- Design a vector baseline where the graph is the only difference.
- Report results per question type, in percentage points over the baseline, with intervals.
- Measure the cost side: graph build time, LLM tokens and query latency.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    V[(Live vault)] -->|freeze + manifest hash| S[(Snapshot)]
    S -->|remove 10% of links| HL[Hidden links set]
    S -->|questions from notes,<br/>other model| QS[Known-source questions]
    S -->|plant old facts| PL[Staleness and<br/>contradiction sets]
    HL -->|Recall@10| R[Results per type]
    QS -->|B0 vs B2/B3| R
    PL -->|precision, recall| R
    R -->|pp over B0 + CI| REP[Report + CI gates]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class QS,REP key
```

> [!info] Estado 2026
> GraphRAG papers (Microsoft's "From Local to Global", LightRAG) mostly report LLM-judged win rates on global questions, which say little about multi-hop accuracy or cost. The practice that holds up is task-specific ground truth, a controlled vector baseline, judges validated against humans ([[06 - Large Language Models/20 - RAG Evaluation Deep Dive/08 - Judge Validation and Evaluation at Scale|E2]]) and indexing cost reported next to quality. Verified: 2026-12.

---

## 1. The family: evaluation sets for GraphRAG
| Set | How it is built | Measures |
|---|---|---|
| Hidden links | Remove ~10% of edges from a frozen copy | Link prediction: Recall@10 of the removed target |
| **Known-source questions** | Generate questions from one note or a linked pair; store type, source notes, expected answer | Accuracy and citation precision per type |
| Global questions | Questions about themes and coverage | Judged against a hand-written reference summary |
| Planted staleness | Insert outdated versions and dates | Precision and recall of stale detection |
| Planted contradictions | Insert opposite claims in two notes | Precision and recall of contradiction detection |
| Unanswerable | Topics absent from the corpus | Abstention F1 |

Known-source questions are the core: because each question remembers which notes it came from, you can grade both the answer and **whether retrieval found the right notes**, separately.

## 2. Building known-source questions
| Type | Share | Built from |
|---|:-:|---|
| 1 hop | 30% | One note |
| 2-3 hops | 30% | A linked pair or a short path |
| Comparison | 15% | Two notes about alternatives |
| Global | 10% | A community or folder |
| Unanswerable | 15% | A topic not in the corpus |

⚠️ Generate questions with a **different model** from the one that answers; a model asking itself questions tends to phrase them the way it will retrieve them.
⚠️ Review a stratified ~10% by hand and report the bad-question rate; a set with 20% broken questions caps every score.
Caso real: P4 generates ~300 questions from a frozen snapshot of the vault, by area and language, and reviews about 30 by hand.

## 3. Hidden links: a free retrieval test
```python
import random

def hide_links(edges: list[tuple[str, str]], share=0.10, seed=7):
    rng = random.Random(seed)
    hidden = set(rng.sample(edges, int(len(edges) * share)))     # WHY: fixed seed, reproducible
    kept = [e for e in edges if e not in hidden]
    return kept, sorted(hidden)

def recall_at_k(hidden, predict, k=10):
    hits = sum(1 for src, dst in hidden if dst in predict(src, k))   # WHY: is the removed target in top-k?
    return hits / len(hidden)

kept, hidden = hide_links([(f"n{i}", f"n{i + 1}") for i in range(100)])   # 100 unique links
print(len(kept), len(hidden))                                     # -> 90 10
```
💡 The same set compares retrievers fairly: node similarity on the graph, embeddings of the note text, or both fused. A graph that cannot recover its own removed links will not find multi-hop context either.

## 4. A baseline where the graph is the only variable
| Held constant | Changed |
|---|---|
| Chunks, embeddings, vector index | B0: vector only |
| LLM, prompt, temperature, context budget | B2: local graph search |
| Reranker, number of passages | B3: global search |
| Question set and judge | B4: hybrid RRF |

❌ Comparing your GraphRAG against "an old vector RAG project" with other chunks, another model and another prompt: any difference has five explanations.
✅ One codebase with a `retrieval_mode` switch, so B0 and GraphRAG differ in one line.

## 5. Reporting: per type, in points, with intervals
```python
import numpy as np

def pp_gain(b0: np.ndarray, gx: np.ndarray, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    d = gx - b0                                              # WHY: paired: same questions
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return round(100 * d.mean(), 1), round(100 * lo, 1), round(100 * hi, 1)   # -> pp, CI low, CI high

# report one row per question type: "2-3 hops: B2 = B0 + 12.4 pp [6.1, 18.9]"
```
| Report column | Why |
|---|---|
| Question type | Graph gains are usually multi-hop and global; 1-hop can tie or lose |
| B0 score, GraphRAG score | Absolute level |
| Gain in pp with 95% CI | Is the difference real? |
| Retrieval recall of source notes | Did it find the right notes, regardless of the answer? |
| Build cost (minutes, tokens, $) | Microsoft GraphRAG can cost far more to index |
| p95 query latency | Global search is slower |

⚠️ Set targets **after** measuring B0 ("B0 + X pp"); a target written before the baseline is a guess.
Caso real: P4 reports B0, B2, B3 and B4 per question type in pp over B0, and adds Microsoft GraphRAG and LightRAG on one vault area to compare quality and build cost.

---

## 🧠 Cheat Sheet
| Question | Answer |
|---|---|
| Ground truth | Built from the corpus: hidden links, known-source questions, planted facts |
| Frozen data | Snapshot with a manifest of content hashes |
| Question generator | A different model; 10% stratified human review |
| Baseline | Same stack, `retrieval_mode=vector`; one variable |
| Metrics | Accuracy, citation precision, source recall, abstention F1, Recall@10 |
| Reporting | Per type, pp over B0, paired bootstrap CI |
| Cost | Build tokens and time, query p95 |
| Targets | Set after measuring B0 |

## 🎤 Interview Angle
- **Trade-off:** generated question sets are cheap and large but inherit the generator's blind spots; hand review of a stratified sample bounds that error.
- **30-second answer:** "I evaluate on a frozen snapshot with ground truth built from the corpus: hidden links for Recall@10, about 300 questions that remember their source notes, and planted stale facts. The baseline is the same pipeline in vector mode, so the graph is the only variable. I report each question type in percentage points over the baseline with a bootstrap interval, plus build cost and latency."

## 🔁 Recall
> [!question]- Why do known-source questions beat plain question-answer pairs?
> They let you grade retrieval (did it find the source notes?) separately from the answer.

> [!question]- What does the hidden-links set measure?
> Whether the system can recover removed edges: link prediction as Recall@10.

> [!question]- Why must the baseline share everything except the graph?
> Otherwise a difference could come from chunks, model, prompt or reranker instead of the graph.

> [!question]- Why report per question type?
> Graph gains concentrate in multi-hop and global questions; an average can hide a loss on 1-hop ones.

> [!question]- Why generate questions with a different model from the one that answers?
> A model questioning itself phrases questions the way it retrieves, which inflates the score.

## References
- [Edge et al. 2024: From Local to Global, a GraphRAG approach](https://arxiv.org/abs/2404.16130)
- [Guo et al. 2024: LightRAG](https://arxiv.org/abs/2410.05779)
- [Yang et al. 2018: HotpotQA, multi-hop question answering](https://arxiv.org/abs/1809.09600)

⬅️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/05 - Temporal Knowledge Graphs with Graphiti|05 Temporal KGs]] · ➡️ [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/07 - Bridge to Project - GraphRAG over an Obsidian Vault|07 Bridge to Project]] · 🧭 [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/00 - Welcome to GraphRAG and Knowledge Graph Engineering|Course]] · 🛠️ P4 M2, M3, M8
