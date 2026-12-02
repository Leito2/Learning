# 🔍 01 - Search APIs and Self-Hosted Metasearch

An agent that depends on one search API inherits that API's quota, price, index and outages. In tests for P4, a popular agent search API returned weak results for technical queries, and its credits ran out mid-research. A self-hosted metasearch engine asks many engines at once, has no quota of its own and costs nothing but a container.

## 🎯 Objectives
- Compare commercial search APIs on cost model, result quality, quotas and lock-in.
- Run SearXNG in Docker with JSON output and a chosen set of engines.
- Call it from Python with timeouts, and handle engines that fail or block.
- Decide when a commercial API is still worth adding as one more provider.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    A[Agent tool<br/>web_search] -->|GET /search?format=json| S[SearXNG<br/>Docker]
    S -->|parallel| E1[DuckDuckGo]
    S -->|parallel| E2[Brave]
    S -->|parallel| E3[GitHub]
    S -->|parallel| E4[Stack Overflow]
    S -->|parallel| E5[arXiv, Wikipedia]
    E1 -->|results| S
    S -->|merged JSON: url, title,<br/>content, engines| A
    A -.->|optional extra provider| X[Exa / Brave API]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class S key
```

> [!info] Estado 2026
> SearXNG is actively maintained and ships an official Docker image; JSON output must be enabled in `settings.yml` (`search.formats`). Engines can block heavy automated traffic, so results vary by engine and by day. Commercial agent search APIs (Tavily, Exa, Brave Search API, Serper, You.com) change free tiers and prices often, and some have changed owners; treat any price in this note as a snapshot and check the vendor page. Verified: 2026-12.

---

## 1. The family: search providers for agents
| Provider | Model | Strength | Watch out for |
|---|---|---|---|
| Tavily | Agent-focused API, answers + snippets | One call returns ready-to-use context | Credits, ownership changes, weak on niche technical queries in P4's tests |
| Exa | Neural (embedding) search API | Finds pages "like this", good for research | Paid beyond a free tier; different results from keyword engines |
| Brave Search API | Own independent index | Not a Google/Bing reseller; keyword search | Quotas and plan changes |
| Serper and similar | Google results through an API | Familiar ranking | Terms of use, cost per query |
| **SearXNG (self-hosted)** | Metasearch over many engines | No API key, no quota of its own, private, configurable engines | You run it; individual engines can rate-limit or block it |

¡Sorpresa! "Best search API" depends on the query mix. Technical questions about library versions are often answered better by GitHub, Stack Overflow and the package registry than by any general web index, which a metasearch engine can query together.
Caso real: P4 drops Tavily and uses SearXNG as the default provider, with Exa only as an optional extra for comparison.

## 2. SearXNG in Docker with JSON output
```yaml
# searxng/settings.yml (only the parts that matter here)
use_default_settings: true
server:
  secret_key: "change-me"          # WHY: required; generate a random value
  limiter: false                   # WHY: private instance, only your agent calls it
search:
  formats: [html, json]            # WHY: JSON is off by default
engines:
  - name: duckduckgo
    disabled: false
  - name: github
    disabled: false
  - name: stackoverflow
    disabled: false
```
```bash
docker run -d --name searxng -p 8080:8080 \
  -v "$PWD/searxng:/etc/searxng" searxng/searxng:latest
curl "http://localhost:8080/search?q=kfp.local+DockerRunner&format=json" | head -c 300
```
⚠️ Never expose a SearXNG instance with the limiter off to the internet: it becomes a free proxy for anyone, and engines will block your IP.
💡 Pin a small set of engines per category (general, IT, science) instead of enabling everything: fewer engines answer faster and block you less.

## 3. Calling it from the agent
```python
import httpx

async def web_search(q: str, categories: str = "general,it", k: int = 10) -> list[dict]:
    params = {"q": q, "format": "json", "categories": categories, "language": "en"}
    async with httpx.AsyncClient(timeout=8.0) as client:          # WHY: one slow engine must not stall the agent
        r = await client.get("http://localhost:8080/search", params=params)
        r.raise_for_status()
        data = r.json()
    if data.get("unresponsive_engines"):
        log.warning("engines down: %s", data["unresponsive_engines"])   # WHY: see which engine blocks
    return [{"url": x["url"], "title": x["title"], "snippet": x.get("content", ""),
             "engines": x.get("engines", [])} for x in data["results"][:k]]
```
| Field | Use |
|---|---|
| `results[].url`, `title`, `content` | Candidates for crawling (note 02) |
| `results[].engines` | How many engines agreed: a weak relevance signal |
| `unresponsive_engines` | Engines that timed out or blocked; alert if one is always down |
| `suggestions`, `answers` | Query reformulations; rarely needed |

❌ Feeding SearXNG snippets straight into the answer prompt: snippets are short, sometimes stale and written for humans skimming a page.
✅ Use search to choose URLs, then crawl and extract the pages themselves (note 02).

## 4. Cost and quota math
$$\text{monthly cost} = \text{queries per research} \times \text{researches per month} \times \text{price per query}$$

```python
queries_per_research = 12          # planner fan-out: 4 sub-questions x 3 phrasings
researches_per_month = 300
price_per_query = 0.008            # assumption: a typical paid search API tier
print(queries_per_research * researches_per_month * price_per_query)   # -> 28.8 dollars
# SearXNG: the same 3,600 queries cost the container's electricity
```
| Choose a commercial API when | Choose SearXNG when |
|---|---|
| You need one call that returns answers, not links | You need many queries, privacy and no vendor lock-in |
| Neural "find similar" search matters | Technical sources (GitHub, Stack Overflow, arXiv) matter |
| You cannot run containers | A small container fits your budget (it does in 8 GB RAM) |

Caso real: P4 keeps a provider interface, so adding Exa or another API later is one adapter, measured in the same benchmark (note 05).

---

## 🧠 Cheat Sheet
| Need | Use |
|---|---|
| Default provider, $0 | SearXNG in Docker, JSON enabled, limiter off only when private |
| Technical queries | Enable GitHub, Stack Overflow, arXiv engines |
| Timeouts | ~8 s per request; log `unresponsive_engines` |
| Snippets | Choose URLs only; crawl for content |
| Commercial API | Optional extra provider behind the same interface |
| Prices | Snapshot only; recheck vendor pages |
| Engine health | Alert when the same engine is always unresponsive |

## 🎤 Interview Angle
- **Trade-off:** a commercial API is one line of code and someone else's uptime; self-hosted metasearch has no quota and no lock-in, but you maintain it and its engines can block you.
- **30-second answer:** "I replaced a single search API with a self-hosted SearXNG that queries general, code and science engines in parallel and returns JSON. The agent uses search only to pick URLs, then crawls the pages. A provider interface lets me add Exa or another API as one more source, and a judged benchmark decides whether it earns its cost."

## 🔁 Recall
> [!question]- Why is JSON output not enough by default in SearXNG?
> It is disabled; you must add `json` to `search.formats` in `settings.yml`.

> [!question]- Why not answer from search snippets?
> They are short, sometimes stale and written for skimming; crawl the page for the real content.

> [!question]- What is the risk of exposing a private SearXNG instance?
> With the limiter off it becomes an open proxy, and engines block your IP.

> [!question]- When is a commercial search API still worth it?
> For neural similar-page search or one-call answers, measured as an extra provider.

> [!question]- What does the `engines` field of a result tell you?
> How many engines returned it: agreement across engines is a weak relevance signal.

## References
- [SearXNG documentation: Search API](https://docs.searxng.org/dev/search_api.html)
- [SearXNG documentation: settings.yml](https://docs.searxng.org/admin/settings/settings.html)
- [Exa API documentation](https://docs.exa.ai/)

⬅️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/00 - Welcome to Web Research Tooling for Agents|00 Welcome]] · ➡️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/02 - Crawling and Extraction to Markdown|02 Crawling and Extraction]] · 🧭 [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/00 - Welcome to Web Research Tooling for Agents|Course]] · 🛠️ P4 M6
