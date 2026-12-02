# 📚 03 - Scholarly and Primary Sources

"Is Bytewax still maintained?" has a better source than any blog post: the package registry and the repository. "What is the original GraphRAG paper?" is answered by arXiv, not by a summary of a summary. Primary sources are structured, free and authoritative; an agent should ask them first and use the open web for context.

## 🎯 Objectives
- Rank sources by authority and pick the primary one for each kind of claim.
- Query arXiv, OpenAlex and Semantic Scholar for papers, citations and open-access links.
- Use the PyPI JSON API and the GitHub API as ground truth for versions and maintenance.
- Turn those signals into a staleness rule for technical notes.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    Q[Claim to check] -->|paper or topic| SC[scholar tools]
    Q -->|library or project| PK[package and repo tools]
    SC -->|Atom feed| AX[arXiv]
    SC -->|works, citations, DOI| OA[OpenAlex]
    SC -->|citations, influence| S2[Semantic Scholar]
    PK -->|latest version, release dates| PY[PyPI JSON]
    PK -->|archived, last push, releases| GH[GitHub API]
    PY -->|signals| ST[Staleness rule]
    GH -->|signals| ST
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class PY,GH key
```

> [!info] Estado 2026
> arXiv's export API returns Atom XML and asks clients to keep a slow request rate. OpenAlex indexes hundreds of millions of works; per P4's plan it requires a free API key with a daily quota since 2026. Semantic Scholar's Graph API works without a key at low rate limits, higher with one. PyPI's JSON API (`/pypi/<name>/json`) and GitHub's REST API (`/repos/{owner}/{repo}`, with an `archived` flag) are the most reliable signals for package versions and project status. Verified: 2026-12.

---

## 1. The family: kinds of sources
| Kind | Examples | Trust for |
|---|---|---|
| **Primary** | Official docs, the repo, the package registry, the original paper, release notes | Versions, APIs, dates, what a method actually claims |
| Secondary | Engineering blogs, tutorials, conference talks | How people use it, trade-offs in practice |
| Tertiary | Aggregators, listicles, AI-written summaries | Discovering names; never as evidence |
| Community | Stack Overflow, GitHub issues, forums | Bugs and workarounds, with a date |

Ask the primary source first, then let secondary sources explain it. A claim supported only by tertiary sources is unsupported.
Caso real: P4's Fact-Auditor prefers registry, repo, docs and paper sources when it checks a claim, and marks tertiary-only claims as weak.

## 2. Scholarly APIs
| API | Best for | Key facts |
|---|---|---|
| arXiv | Preprints by topic, newest first | Atom XML; be slow (one request every few seconds) |
| **OpenAlex** | Works, authors, citations, DOI lookup, open-access links | JSON, filters (`from_publication_date`, `is_oa`), free key with quota |
| Semantic Scholar | Citation graph, influential citations, recommendations | JSON; key raises the rate limit |

```python
import httpx

def openalex_search(q: str, since: str = "2024-01-01", n: int = 10) -> list[dict]:
    r = httpx.get("https://api.openalex.org/works", timeout=10, params={
        "search": q,
        "filter": f"from_publication_date:{since}",           # WHY: recent work only
        "sort": "cited_by_count:desc", "per_page": n,
        "api_key": OPENALEX_KEY})                               # WHY: required since 2026 (free quota)
    r.raise_for_status()
    return [{"title": w["title"], "year": w["publication_year"], "doi": w.get("doi"),
             "cited_by": w["cited_by_count"],
             "pdf": (w.get("open_access") or {}).get("oa_url")}  # WHY: legal full text when it exists
            for w in r.json()["results"]]
```
⚠️ Citation counts favor old papers: sort by citations **within** a date window, or you will always get the 2020 paper instead of the 2025 follow-up.
💡 Resolve a paper to its DOI or arXiv id once, then use that id everywhere: titles vary between sources, ids do not.

## 3. PyPI and GitHub: truth for versions
```python
import httpx
from datetime import datetime, timezone

def package_info(name: str) -> dict:
    d = httpx.get(f"https://pypi.org/pypi/{name}/json", timeout=10).json()
    files = d["releases"].get(d["info"]["version"], [])
    uploaded = max((f["upload_time_iso_8601"] for f in files), default=None)
    return {"latest": d["info"]["version"], "released": uploaded,
            "inactive": any("Inactive" in c for c in d["info"]["classifiers"])}   # WHY: maintainer says so

def repo_status(owner_repo: str, token: str | None = None) -> dict:
    h = {"Authorization": f"Bearer {token}"} if token else {}
    r = httpx.get(f"https://api.github.com/repos/{owner_repo}", headers=h, timeout=10).json()
    return {"archived": r["archived"], "pushed_at": r["pushed_at"], "stars": r["stargazers_count"]}
```
| Signal | Source | Strength |
|---|---|---|
| Repository archived | GitHub `archived: true` | Very strong: read-only by the owner |
| "Development Status :: 7 - Inactive" | PyPI classifiers | Strong |
| No release for 18+ months | PyPI release dates | Medium: some stable tools release rarely |
| Last push long ago | GitHub `pushed_at` | Medium |
| Deprecation notice in README or docs | Crawled page (note 02) | Strong, needs extraction |

⚠️ Unauthenticated GitHub API calls have a low hourly limit; use a token with no scopes (read-only public data) for batches.
Caso real: P4's staleness audit flags TorchServe (repository archived in 2025) and Bytewax (no releases since late 2024) from these signals.

## 4. A staleness rule
```python
def staleness(pkg: dict, repo: dict, today: datetime) -> tuple[str, list[str]]:
    reasons = []
    if repo["archived"]:
        reasons.append("repository archived")
    if pkg["inactive"]:
        reasons.append("PyPI status: inactive")
    if pkg["released"]:
        age = (today - datetime.fromisoformat(pkg["released"].replace("Z", "+00:00"))).days
        if age > 540:
            reasons.append(f"no release for {age} days")
    level = "stale" if repo["archived"] or pkg["inactive"] else ("watch" if reasons else "ok")
    return level, reasons                                    # WHY: reasons go into the report
```
💡 Report the reasons, not only the label: "archived on GitHub" convinces a reader; "stale" alone does not.

---

## 🧠 Cheat Sheet
| Claim | Ask first |
|---|---|
| Latest version, release date | PyPI JSON API |
| Maintained or archived | GitHub API (`archived`, `pushed_at`) |
| Original method | arXiv / the paper's DOI |
| Related and recent work | OpenAlex with a date filter |
| Citation context | Semantic Scholar |
| How people use it | Secondary sources, dated |
| Staleness | Archived or inactive → stale; old release → watch; always with reasons |

## 🎤 Interview Angle
- **Trade-off:** structured primary sources are precise and free but narrow; the open web is broad but noisy, so the agent asks the registries and paper indexes first and the web for context.
- **30-second answer:** "For technical claims my agent goes to primary sources: PyPI for versions and release dates, GitHub for archived status and activity, arXiv and OpenAlex for papers with DOIs and open-access links. A staleness rule combines those signals and reports the reasons, which is how P4 flags notes that still recommend archived tools."

## 🔁 Recall
> [!question]- Which source settles "is this library still maintained"?
> GitHub (`archived`, last push) and PyPI (release dates, Inactive classifier), not blogs.

> [!question]- Why filter by date before sorting by citations?
> Citation counts favor old papers; a window keeps recent work visible.

> [!question]- Why is "no release for 18 months" only a watch signal?
> Some mature tools release rarely while still maintained.

> [!question]- Why resolve papers to DOIs or arXiv ids?
> Titles vary between sources; ids are stable keys for dedup and citation.

> [!question]- What level does the rule give a package with no release for two years but an active repo?
> "watch", with the reason listed; only an archived repo or an Inactive classifier makes it "stale".

## References
- [OpenAlex API documentation](https://docs.openalex.org/)
- [PyPI JSON API](https://docs.pypi.org/api/json/)
- [GitHub REST API: Repositories](https://docs.github.com/en/rest/repos/repos)

⬅️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/02 - Crawling and Extraction to Markdown|02 Crawling and Extraction]] · ➡️ [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/04 - Fusion, Reranking and Source Quality|04 Fusion and Reranking]] · 🧭 [[07 - AI Agents y Agentic Systems/20 - Web Research Tooling for Agents/00 - Welcome to Web Research Tooling for Agents|Course]] · 🛠️ P4 M6
