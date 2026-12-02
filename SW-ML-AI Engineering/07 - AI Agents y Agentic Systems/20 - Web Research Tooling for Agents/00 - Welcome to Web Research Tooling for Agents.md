# 🌐 00 - Welcome to Web Research Tooling for Agents

A research agent is only as good as what it reads. One search API returns ten snippets, the agent quotes a content farm, and a hidden line on a page tells it to ignore its instructions. Web research tooling is three jobs done well: **find** the right sources, **read** them as clean text, and **trust** them only as data.

## 🎯 Objectives
- Explain what an agent needs from the web: discovery, extraction, verification and safety.
- Choose between commercial search APIs and a self-hosted stack, with numbers.
- Build a multi-provider pipeline: metasearch, crawling, scholarly and package sources, fusion and reranking.
- Treat web content as untrusted data and measure search quality with judged relevance.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    Q[Agent query] -->|fan-out| N1[01 Search APIs<br/>and SearXNG]
    Q -->|academic or package| N3[03 Scholarly and<br/>primary sources]
    N1 -->|URLs| N2[02 Crawl and<br/>extract to Markdown]
    N2 -->|documents| N4[04 Fusion, rerank,<br/>source quality]
    N3 -->|records| N4
    N4 -->|untrusted evidence| N5[05 Prompt injection<br/>defenses]
    N5 -->|apply| N6[06 Bridge:<br/>P4 web-mcp]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class N4,N5 key
```

> [!info] Estado 2026
> Commercial search APIs for agents (Tavily, Exa, Brave Search API, Serper and others) keep changing prices, free tiers and owners; P4's plan records that Tavily changed owner in 2026. Self-hosted metasearch (SearXNG) and open crawlers (Crawl4AI, trafilatura) are mature, and prompt injection through retrieved content is ranked first in the OWASP Top 10 for LLM applications. Check current prices and quotas before choosing a provider. Verified: 2026-12.

## 🧭 The family: ways to give an agent the web
| Option | What it is | Trade-off |
|---|---|---|
| Built-in model web search | The LLM provider searches for you | Easy; opaque sources, provider lock-in, cost per call |
| One commercial search API | Tavily, Exa, Brave: query in, results out | Fast to start; quotas, cost and quality depend on one vendor |
| **Own multi-provider stack** | SearXNG + crawler + scholarly and package APIs + fusion | More parts; no quotas, private, measurable, robust to one source failing |
| Browser agent | An agent drives a real browser | Handles logins and complex flows; slow and costly per page |

## 📖 Glossary
| Term | Meaning |
|------|---------|
| **Metasearch** | One query sent to many search engines, results merged |
| **SearXNG** | Open-source, self-hostable metasearch engine with JSON output |
| **Crawling** | Downloading pages, possibly rendering JavaScript |
| **Boilerplate removal** | Dropping menus, ads and footers to keep the main text |
| **Primary source** | The origin of a fact: official docs, the repo, the paper, the package registry |
| **OpenAlex** | Open index of scholarly works, authors and citations |
| **Fan-out** | Sending one query to several providers in parallel |
| **RRF** | Reciprocal Rank Fusion: merge ranked lists by rank |
| **Cross-encoder** | A model that scores a query and a passage together; precise reranking |
| **Prompt injection** | Text in data that tries to act as instructions to the model |
| **Spotlighting** | Marking untrusted text so the model treats it as data |
| **nDCG@k** | Ranking quality that rewards relevant results near the top |

## 🗺️ The course
| # | Note | You will learn |
|---|------|----------------|
| 01 | Search APIs and Self-Hosted Metasearch | Tavily, Exa, Brave, SearXNG: cost, quality, quotas; SearXNG with JSON |
| 02 | Crawling and Extraction to Markdown | Crawl4AI vs trafilatura, JavaScript pages, clean Markdown, robots and rate limits |
| 03 | Scholarly and Primary Sources | arXiv, OpenAlex, Semantic Scholar; PyPI and GitHub as truth for versions |
| 04 | Fusion, Reranking and Source Quality | Fan-out, RRF, dedup, cross-encoder, source scores, cache |
| 05 | Untrusted Content and Prompt Injection | Content as data, delimiting, Prompt Guard, role-limited tools; provider benchmark |
| 06 | Bridge to Project: The Search Stack of P4 | Cheat sheet and checklist for P4 M6 (`web-mcp`) |

Related: [[07 - AI Agents y Agentic Systems/15 - MCP and Agentic Protocols/00 - Welcome to MCP and Agentic Protocols|MCP and Agentic Protocols]] · [[06 - Large Language Models/15 - LLM Security and Guardrails/01 - Prompt Injection and Defense|Prompt Injection and Defense]].

🛠️ **Applied in:** P4 `graphrag-research-agents`, milestone M6: the `web-mcp` server (SearXNG, Crawl4AI, PyPI, GitHub), `scholar-mcp` (arXiv, OpenAlex) and the staleness audit.

➡️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/01 - Search APIs and Self-Hosted Metasearch|01 Search APIs and Self-Hosted Metasearch]]
