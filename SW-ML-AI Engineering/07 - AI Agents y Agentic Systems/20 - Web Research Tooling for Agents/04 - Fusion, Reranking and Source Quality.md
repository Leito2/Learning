# 🧬 04 - Fusion, Reranking and Source Quality

Four providers return forty results: the same docs page three times with different tracking parameters, a content farm that copied it, a forum thread from 2019, and the one GitHub issue that answers the question at rank 31. Fusion, deduplication, reranking and a source-quality prior turn that pile into the five documents the agent should actually read.

## 🎯 Objectives
- Fan a query out to several providers with timeouts and per-provider breakers.
- Fuse ranked lists with RRF and deduplicate by canonical URL and content.
- Rerank extracted passages with a local cross-encoder on CPU.
- Combine relevance with a source-quality prior, and cache each layer.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    Q[Query] -->|fan-out, timeout each| P1[SearXNG]
    Q -->|if academic| P2[OpenAlex / arXiv]
    Q -->|if a library| P3[PyPI / GitHub]
    P1 -->|ranked list| F[RRF fusion]
    P2 -->|ranked list| F
    P3 -->|ranked list| F
    F -->|top 20| D[Dedup: canonical URL<br/>+ content hash]
    D -->|crawl, chunk| R[Cross-encoder<br/>rerank on CPU]
    R -->|relevance x quality prior| TOP[Top 5 documents]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class F,R key
```

> [!info] Estado 2026
> Small cross-encoders (MS MARCO MiniLM, BGE reranker base, multilingual variants) run on CPU in tens of milliseconds per passage, especially exported to ONNX; hosted reranking APIs exist but add cost and a network hop. RRF remains the default way to fuse heterogeneous rankers because it needs no score calibration. Verified: 2026-12.

---

## 1. Fan-out with timeouts and breakers
```python
import asyncio

async def fan_out(q: str, providers: dict, timeout: float = 8.0) -> dict[str, list[dict]]:
    async def call(name, fn):
        if breaker[name].is_open():                     # WHY: a provider failing repeatedly is skipped
            return name, []
        try:
            res = await asyncio.wait_for(fn(q), timeout)
            breaker[name].success()
            return name, res
        except Exception:
            breaker[name].failure()
            return name, []                             # WHY: one failure never fails the research
    pairs = await asyncio.gather(*(call(n, f) for n, f in providers.items() if wanted(n, q)))
    return dict(pairs)
```
💡 `wanted(name, q)` routes cheaply: academic phrasing goes to OpenAlex and arXiv, a library name goes to PyPI and GitHub, everything goes to SearXNG.
⚠️ If every provider fails, fall back to a vault-only answer and say so; never let the agent invent sources.

## 2. Fuse, then deduplicate
Fuse the provider lists with RRF ($k = 60$; formula and code in [[06 - Large Language Models/35 - GraphRAG and Knowledge Graph Engineering/04 - GraphRAG Retrieval Patterns|GraphRAG note 04]]), keep the top ~20, then collapse duplicates.

```python
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

TRACKING = ("utm_", "ref", "fbclid", "gclid")

def canonical(url: str) -> str:
    s = urlsplit(url)
    host = s.netloc.lower().removeprefix("www.")
    query = urlencode([(k, v) for k, v in parse_qsl(s.query) if not k.startswith(TRACKING)])
    path = s.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, query, ""))     # WHY: drop fragment, force https

print(canonical("http://www.Docs.example.com/guide/?utm_source=x#install"))
# -> https://docs.example.com/guide
```
| Duplicate type | Detection |
|---|---|
| Same page, different URL | Canonical URL (tracking params, `www`, scheme, slash, fragment) |
| Mirror or copied page | Hash of the extracted Markdown (note 02) |
| Near-copy (content farm) | Embedding cosine > ~0.95 or MinHash; keep the higher-quality domain |

¡Sorpresa! Without dedup, a page syndicated to three domains wins RRF by appearing in three lists, and the agent "confirms" a claim three times from one source.

## 3. The family: ways to rerank
| Reranker | How | Use it when |
|---|---|---|
| None (fused order) | Trust provider ranks | Prototypes only |
| Bi-encoder similarity | Embed query and passage separately, cosine | Fast first filter over many passages |
| **Cross-encoder** | One model reads query and passage together, outputs a score | Final ordering of 20-100 passages on CPU |
| LLM reranker | An LLM scores or sorts passages | Hard cases; slow and costly |

```python
from sentence_transformers import CrossEncoder

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")      # WHY: small, CPU-friendly
def rerank(q: str, docs: list[dict], keep: int = 5) -> list[dict]:
    pairs = [(q, chunk) for d in docs for chunk in d["chunks"][:3]]   # WHY: first chunks, not snippets
    scores = ce.predict(pairs)
    best = {}
    for (_, chunk), s, d in zip(pairs, scores, [d for d in docs for _ in d["chunks"][:3]]):
        best[d["url"]] = max(best.get(d["url"], -1e9), float(s))    # WHY: a doc scores by its best passage
    for d in docs:
        d["relevance"] = best.get(d["url"], -1e9)
    return sorted(docs, key=lambda d: d["relevance"] * quality(d["url"]), reverse=True)[:keep]
```
⚠️ Rerank the **extracted content**, not the search snippet: snippets are short and written to attract clicks, so a cross-encoder on snippets ranks clickbait well.
⚠️ The multiplication assumes positive scores; with raw logits, convert relevance to a probability (sigmoid) first or rank by relevance and break ties with quality.

## 4. A source-quality prior
| Tier | Examples | Weight |
|---|---|---|
| Primary | Official docs domains, `github.com`, `pypi.org`, `arxiv.org`, `doi.org` | 1.0 |
| Reputable secondary | Known engineering blogs, conference sites | 0.8 |
| Community | Stack Overflow, forums (check the date) | 0.6 |
| Unknown | Everything else | 0.5 |
| Blocklisted | Known content farms, SEO spam | 0 (drop) |

💡 Keep the tier list as data (a YAML file), not code, and review it when the benchmark shows a bad domain winning.
Caso real: P4 boosts registries, repos, docs and papers, and drops a blocklist of content farms before reranking.

## 5. Cache every layer
| Layer | Key | TTL |
|---|---|---|
| Search results | provider + normalized query | ~1 day |
| Extracted page | canonical URL | ~7 days |
| Package and repo status | package or repo name | ~1 day |
| Rerank scores | query hash + document hash | Until either changes |

---

## 🧠 Cheat Sheet
| Step | Rule |
|---|---|
| Fan-out | Route by query type; timeout and breaker per provider |
| Failure | Skip the provider; all down → vault-only, said explicitly |
| Fusion | RRF, k = 60, top ~20 |
| Dedup | Canonical URL → content hash → near-duplicate similarity |
| Rerank | Local cross-encoder on extracted chunks; doc = best chunk |
| Prior | Source tier weight; blocklist drops |
| Cache | Search 1 day, pages 7 days, status 1 day |

## 🎤 Interview Angle
- **Trade-off:** more providers raise recall but bring duplicates and noise; dedup, a cross-encoder and a source prior restore precision at a small CPU cost.
- **30-second answer:** "My agent fans each query out to the providers that fit it, with a timeout and a breaker each, fuses the lists with RRF, and deduplicates by canonical URL and content hash. A local cross-encoder reranks the extracted passages, not the snippets, and a source-quality prior favors registries, repos, docs and papers. Every layer is cached, so repeated research is almost free."

## 🔁 Recall
> [!question]- Why deduplicate after fusion?
> A syndicated page appears in several lists and wins RRF unfairly, confirming one claim several times.

> [!question]- Why rerank extracted content instead of snippets?
> Snippets are short and written to attract clicks; the content is what the agent will cite.

> [!question]- What does a breaker per provider protect?
> The research from waiting on a provider that keeps failing.

> [!question]- Why keep source tiers as data?
> So the list can be reviewed and changed when the benchmark shows a bad domain winning, without code changes.

## References
- [Nogueira and Cho 2019: Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085)
- [Cormack et al. 2009: Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- [Sentence Transformers: Cross-encoders](https://sbert.net/docs/cross_encoder/usage/usage.html)

⬅️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/03 - Scholarly and Primary Sources|03 Scholarly and Primary Sources]] · ➡️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/05 - Untrusted Content and Prompt Injection|05 Untrusted Content]] · 🧭 [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/00 - Welcome to Web Research Tooling for Agents|Course]] · 🛠️ P4 M6
