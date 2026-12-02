# 🕷️ 02 - Crawling and Extraction to Markdown

Search gives URLs; the answer lives in the page. A raw HTML page is 80% menus, scripts and cookie banners, and a modern docs site may render its content only after JavaScript runs. Extraction turns a URL into clean Markdown an LLM can read, cheaply when the page is simple and with a real browser only when it must.

## 🎯 Objectives
- Choose between a lightweight extractor and a browser-based crawler per page.
- Extract clean Markdown with trafilatura and with Crawl4AI.
- Handle JavaScript-rendered pages, timeouts and failures with a fallback chain.
- Crawl politely: robots.txt, rate limits, identification and caching.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    U[URL from search] -->|robots.txt + rate limit| P{Polite?}
    P -->|blocked| SKIP[Skip, log]
    P -->|allowed| C{Cached?}
    C -->|hit| MD[Clean Markdown]
    C -->|miss| T[trafilatura<br/>no browser]
    T -->|enough text| MD
    T -->|too short: JS page| CR[Crawl4AI<br/>headless Chromium]
    CR -->|rendered + cleaned| MD
    MD -->|hash, cache TTL| OUT[Document for<br/>fusion and rerank]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class T,CR key
```

> [!info] Estado 2026
> Crawl4AI (open source, Apache 2.0) wraps Playwright with an async API that returns LLM-ready Markdown, with content filters, caching and a Docker image. trafilatura remains the standard browser-free extractor for main text and metadata. Both evolve quickly: check the current API (`AsyncWebCrawler`, `CrawlerRunConfig`) and versions before coding. Verified: 2026-12.

---

## 1. The family: ways to get page content
| Tool | How | Use it when |
|---|---|---|
| `httpx` + raw HTML | Download only | You parse a known structure yourself |
| **trafilatura** | HTTP fetch + boilerplate removal, no browser | Static pages: docs, blogs, news; fast and light on RAM |
| Crawl4AI | Headless Chromium via Playwright, then Markdown | JavaScript-rendered pages, lazy loading, multi-page crawls |
| Readability-style extractors | Main-article heuristics | Article pages; weaker on docs and code |
| Browser agent | An LLM drives the browser | Logins and interactions; slow and costly |

¡Sorpresa! Launching Chromium for every page costs seconds and hundreds of MB of RAM. On an 8 GB machine, most pages should never touch the browser: try trafilatura first and escalate only when it returns too little text.

## 2. trafilatura: fast path
```python
import trafilatura

def extract_fast(url: str) -> str | None:
    html = trafilatura.fetch_url(url)                       # WHY: plain HTTP, no browser
    if html is None:
        return None
    return trafilatura.extract(html, output_format="markdown",
                               include_links=True, include_tables=True,
                               favor_precision=True)        # WHY: drop doubtful boilerplate
```
⚠️ An empty or 200-character result from a docs page usually means the content is rendered by JavaScript, not that the page is empty. Treat "too short" as a signal to escalate.

## 3. Crawl4AI: the browser path
```python
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode

async def extract_rendered(url: str) -> str:
    browser = BrowserConfig(headless=True)
    run = CrawlerRunConfig(
        cache_mode=CacheMode.ENABLED,                       # WHY: same URL again -> no browser
        page_timeout=20_000,                                # WHY: ms; a stuck page must not stall research
        excluded_tags=["nav", "footer", "aside", "form"],   # WHY: drop menus and banners
        word_count_threshold=10,                            # WHY: skip tiny text blocks
    )
    async with AsyncWebCrawler(config=browser) as crawler:
        result = await crawler.arun(url=url, config=run)
    return result.markdown if result.success else ""
```
💡 Reuse one crawler (one browser) for a batch of URLs instead of opening a browser per page; it is the main RAM and latency win.
Caso real: P4 runs Crawl4AI in its own container so the browser's memory is capped and isolated from the agents.

## 4. The fallback chain
```python
async def fetch(url: str) -> dict:
    if not robots_allows(url) or not rate_limiter.acquire(domain(url)):
        return {"url": url, "status": "skipped"}
    if (cached := cache.get(url)) is not None:
        return cached
    text = extract_fast(url)
    method = "trafilatura"
    if text is None or len(text) < 800:                     # WHY: likely a JavaScript page
        text, method = await extract_rendered(url), "crawl4ai"
    doc = {"url": url, "status": "ok" if text else "empty", "method": method,
           "markdown": text, "hash": sha256(text or "")}
    cache.set(url, doc, ttl=7 * 24 * 3600)                  # WHY: docs change slowly; a week is fine
    return doc
```
| Field | Why |
|---|---|
| `method` | Measure how often the browser is needed |
| `hash` | Deduplicate mirrors and detect changes (note 04) |
| `status` | Count blocked, empty and failed pages per domain |

## 5. Crawling politely
| Rule | How |
|---|---|
| Respect robots.txt | Check before fetching (`urllib.robotparser`); cache the file per domain |
| Rate limit per domain | e.g. 1 request per second per domain, token bucket |
| Identify yourself | A clear User-Agent for your project, without personal data |
| Cache | Never fetch the same URL twice within the TTL |
| Stop on signals | Back off on HTTP 429 and 503; do not retry in a tight loop |
| Respect terms and paywalls | Do not bypass logins, CAPTCHAs or bot protection |

❌ Retrying a 429 immediately in a loop: the site blocks the IP and your research loses the source entirely.
✅ Honor `Retry-After`, back off exponentially, and mark the domain as cooling down.
Caso real: P4 caches extracted pages in Redis with a TTL, so a repeated deep research over the same topic costs almost no fetches.

---

## 🧠 Cheat Sheet
| Need | Use |
|---|---|
| Static page | trafilatura → Markdown |
| JavaScript page | Crawl4AI (headless Chromium) |
| Decide | Fast path first; escalate when text < ~800 chars |
| Clean output | Exclude nav, footer, aside, forms; keep tables and links |
| Resources | One browser per batch; crawler in its own container |
| Politeness | robots.txt, per-domain rate limit, honest User-Agent, backoff on 429 |
| Cache | URL → document with hash, TTL about a week |

## 🎤 Interview Angle
- **Trade-off:** a headless browser extracts almost anything but costs seconds and hundreds of MB per page; a browser-free extractor is fast and light but misses JavaScript content, so a fallback chain gets both.
- **30-second answer:** "Search only picks URLs. Each URL goes through robots.txt and a per-domain rate limit, then a cache. trafilatura extracts Markdown without a browser; if the text is too short, Crawl4AI renders the page in headless Chromium. Every document keeps its method and content hash, and pages are cached for a week."

## 🔁 Recall
> [!question]- Why try trafilatura before Crawl4AI?
> It needs no browser, so it is much faster and lighter; the browser is only for pages that need JavaScript.

> [!question]- What does a very short extraction from a docs page usually mean?
> The content is rendered by JavaScript; escalate to the browser.

> [!question]- What should happen on HTTP 429?
> Honor `Retry-After`, back off and cool down the domain; never retry in a tight loop.

> [!question]- Why store a content hash for each page?
> To deduplicate mirrors and detect when a page changed.

> [!question]- Why reuse one crawler for a batch of URLs?
> Opening a browser per page costs seconds and hundreds of MB; one browser amortizes that cost.

## References
- [Crawl4AI documentation](https://docs.crawl4ai.com/)
- [trafilatura documentation](https://trafilatura.readthedocs.io/)
- [RFC 9309: Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309)

⬅️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/01 - Search APIs and Self-Hosted Metasearch|01 Search APIs]] · ➡️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/03 - Scholarly and Primary Sources|03 Scholarly and Primary Sources]] · 🧭 [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/00 - Welcome to Web Research Tooling for Agents|Course]] · 🛠️ P4 M6
