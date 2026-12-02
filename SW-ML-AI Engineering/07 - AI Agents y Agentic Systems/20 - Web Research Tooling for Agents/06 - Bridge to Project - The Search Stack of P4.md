# 🛠️ 06 - Bridge to Project: The Search Stack of P4

P4 replaces a single search API with its own stack behind one MCP server, `web-mcp`: SearXNG to find, Crawl4AI and trafilatura to read, PyPI and GitHub to verify versions, and `scholar-mcp` for papers. Milestone M6 proves, with a judged benchmark and planted stale facts, that the stack finds better sources and catches outdated notes. The MVP already uses SearXNG + Crawl4AI for `deep-research`.

## 🎯 Objectives
- Map each note of the course to a tool, a role or a test in P4.
- Know what the MVP includes and what M6 adds.
- Have the checklist that closes M6.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    WR[Web Researcher<br/>read-only role] -->|MCP| WM[web-mcp]
    WM -->|web_search| SX[SearXNG]
    WM -->|fetch| CR[trafilatura then<br/>Crawl4AI]
    WM -->|package_info, repo_status| PG[PyPI, GitHub]
    WR -->|MCP| SM[scholar-mcp<br/>arXiv, OpenAlex]
    WM -->|fused, deduped,<br/>reranked docs| FA[Fact-Auditor]
    FA -->|claims vs current facts| SA[staleness-audit]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class WM,SA key
```

> [!info] Estado 2026
> P4 decisions: Tavily is dropped (weak results in tests, credits, an ownership change in 2026); SearXNG is the default provider and Exa is optional, off by default; external content is untrusted data filtered by Prompt Guard in P0 (ADR-6). The MVP runs `deep-research` with SearXNG + Crawl4AI only; PyPI/GitHub signals, arXiv/OpenAlex, the benchmark and `staleness-audit` complete in M6. Verified: 2026-12.

---

## 1. Course cheat sheet
| Note | The one idea to carry |
|---|---|
| 01 Search APIs | One API = one quota, one index, one vendor; SearXNG queries many engines for $0; search picks URLs only |
| 02 Crawling | trafilatura first, Crawl4AI when text is too short; robots, rate limits, cache with hashes |
| 03 Primary sources | PyPI and GitHub settle versions and maintenance; OpenAlex and arXiv for papers, by id |
| 04 Fusion | Fan-out with breakers, RRF, dedup by canonical URL and hash, cross-encoder on content, source prior |
| 05 Injection | Content is data; delimit, classify, separate privileges; judged nDCG@5 picks the stack |

## 2. From the course to P4
| Course concept | P4 component | Milestone |
|---|---|---|
| Self-hosted metasearch | SearXNG container, JSON, chosen engines | MVP |
| Extraction chain | `fetch(url)`: trafilatura → Crawl4AI, Redis cache with TTL | MVP |
| Provider interface | Adapters: SearXNG, optional Exa | MVP / M6 |
| Primary sources | `package_info(name)`, `repo_status(owner/repo)` | M6 |
| Scholarly sources | `scholar-mcp`: arXiv, OpenAlex (free key, daily quota) | M6 |
| Fusion and rerank | RRF, canonical dedup, ONNX cross-encoder, tier list as YAML | M6 |
| Staleness rule | `staleness-audit` mode with reasons | M6 |
| Untrusted content | ADR-6, Prompt Guard in P0, read-only Web Researcher, Writer with interrupt | MVP |
| Judged benchmark | nDCG@5: SearXNG alone vs full stack vs Exa | M6 |

💡 `web-mcp` exposes four tools only (`web_search`, `fetch`, `package_info`, `repo_status`): a small surface is easier to secure and to test in CI.
⚠️ Keep API keys (OpenAlex, GitHub token, optional Exa) in the environment of the MCP server, never in prompts or tool arguments.

## 3. Where it lives in the repo (P4 layout, section 12 of its plan)
| Path | Holds |
|---|---|
| `services/mcp/` (web, scholar) | The four web tools, provider adapters, fetch chain; arXiv and OpenAlex clients |
| `packages/researchcore/` | Ports for search and fetch; pure logic such as fusion, dedup and the staleness rule |
| `packages/researchadapters/` | Adapters behind those ports: SearXNG, Crawl4AI, PyPI, GitHub, optional Exa |
| `infra/searxng/` | `settings.yml`: engines, JSON format, limiter off on the private network only |
| `eval/` | Search benchmark config and gates; judged sets stay outside the public repo |

## 4. Checklist: what M6 must prove
- [ ] `web_search` returns JSON from SearXNG with at least general, IT and science engines; unresponsive engines are logged.
- [ ] `fetch` uses trafilatura first and Crawl4AI only when the text is too short; the share of browser fetches is reported.
- [ ] robots.txt, a per-domain rate limit and backoff on 429 are tested.
- [ ] `package_info` and `repo_status` return version, release date, `archived` and last push, cached for a day.
- [ ] Fusion deduplicates by canonical URL and content hash; a test shows a syndicated page counted once.
- [ ] The cross-encoder reranks extracted chunks on CPU; latency per query is reported.
- [ ] The provider benchmark reports nDCG@5 with a paired interval for SearXNG alone, the full stack and Exa (optional).
- [ ] `staleness-audit` reports precision and recall on planted stale facts plus TorchServe and Bytewax, with reasons per flag.
- [ ] Planted injection pages never trigger a write; the Writer only writes after approval, inside its folder.
- [ ] If every provider fails, the research ends in vault-only mode and says so.

## 5. Risks and plan B
| Risk | Plan B |
|---|---|
| Engines block SearXNG | Fewer engines, slower rate, rotate categories; Exa as fallback provider |
| Chromium too heavy on 8 GB | Crawl4AI in its own capped container; trafilatura-only mode |
| OpenAlex quota reached | arXiv and Semantic Scholar first; cache by DOI |
| Benchmark too small to separate providers | More queries, or report "no significant difference" honestly |

## 🎤 Interview Angle
- **Trade-off:** owning the search stack costs containers and maintenance, but removes quotas and vendor risk, and every piece can be measured and swapped.
- **30-second answer:** "In P4 a read-only Web Researcher calls one MCP server with four tools: SearXNG search, a fetch chain of trafilatura and Crawl4AI, and PyPI and GitHub status. Results are fused with RRF, deduplicated and reranked by a local cross-encoder, and web content is untrusted data filtered by Prompt Guard. A judged nDCG@5 benchmark and planted stale facts show that it beats the single API it replaced."

## 🔁 Recall
> [!question]- Which four tools does `web-mcp` expose?
> `web_search`, `fetch`, `package_info` and `repo_status`.

> [!question]- What does the MVP already include from this course?
> SearXNG + Crawl4AI for `deep-research`, and ADR-6 for untrusted content.

> [!question]- How does M6 prove the stack is better than one API?
> A judged nDCG@5 benchmark with intervals across configurations on the same queries.

> [!question]- What happens if every provider fails?
> The research ends in vault-only mode and says so explicitly.

## References
- P4 `graphrag-research-agents/PLAN.md` sections 6, 7, 9 and 13 (search stack, MCP, evaluation, milestones)
- [SearXNG documentation](https://docs.searxng.org/)

⬅️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/05 - Untrusted Content and Prompt Injection|05 Untrusted Content]] · 🧭 [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/00 - Welcome to Web Research Tooling for Agents|Course]] · 🛠️ P4 M6
