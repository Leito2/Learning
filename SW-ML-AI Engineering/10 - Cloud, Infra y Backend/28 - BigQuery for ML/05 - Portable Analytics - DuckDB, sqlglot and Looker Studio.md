# 🔁 05 - Portable Analytics - DuckDB, sqlglot and Looker Studio

Analytics SQL that only runs in BigQuery is tested in production, by the dashboard, with real money. Running the same queries on DuckDB over the same Parquet files gives free, offline tests in CI; sqlglot translates the dialect differences; Looker Studio draws the result for free, as long as its refreshes respect the partitions.

## 🎯 Objectives
- Run the analytics SQL locally and in CI with DuckDB over Parquet fixtures.
- Use sqlglot to translate BigQuery SQL to DuckDB and catch dialect gaps early.
- Switch backends with one setting (`ANALYTICS_BACKEND=duckdb|bigquery`).
- Build a Looker Studio dashboard that does not burn the free query terabyte.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    SQL[analytics/sql/*.sql<br/>BigQuery dialect] -->|sqlglot transpile| DK[DuckDB SQL]
    FX[(Parquet fixtures<br/>same schema)] -->|read_parquet| DK
    DK -->|assert expected rows| CI[CI tests, $0]
    SQL -->|ANALYTICS_BACKEND=bigquery| BQ[(BigQuery)]
    BQ -->|partition-filtered views| LS[Looker Studio]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class SQL,DK key
```

> [!info] Estado 2026
> DuckDB (1.x) is the standard in-process analytics engine: it reads Parquet directly, from disk or object storage, with no server. sqlglot is a pure-Python SQL parser and transpiler that supports BigQuery and DuckDB among many dialects; translation is good but not perfect for dialect-specific functions. Looker Studio is free and connects natively to BigQuery; its queries are billed like any other BigQuery query. Verified: 2026-12.

---

## 1. The family: where analytics SQL can run
| Engine | What it is | Use it when |
|---|---|---|
| BigQuery | Serverless warehouse, pay per bytes read | Production data, shared dashboards |
| **DuckDB** | In-process columnar engine, a Python import | Local development, CI tests, notebooks over Parquet |
| Postgres | Row-store OLTP database | The app's transactions, not scans of history |
| Spark SQL | Distributed engine | Data far beyond one machine |

DuckDB reads the same Parquet the exporter loads into BigQuery (note 04), so the same files back both the tests and production. The CI needs no cloud account, no credentials and no money.
Caso real: P3's `analytics/sql/` runs in CI on DuckDB against a 2,000-row fixture; BigQuery is used only when the dashboard is on.

## 2. One SQL, two engines
```python
import duckdb, sqlglot

def run(sql_path: str, backend: str):
    sql = open(sql_path).read()                                     # WHY: written once, BigQuery dialect
    if backend == "bigquery":
        from google.cloud import bigquery
        cfg = bigquery.QueryJobConfig(maximum_bytes_billed=100 * 1024**2)
        return bigquery.Client().query(sql, job_config=cfg).to_dataframe()
    duck_sql = sqlglot.transpile(sql, read="bigquery", write="duckdb")[0]   # WHY: dialect translation
    con = duckdb.connect()
    con.sql("CREATE SCHEMA rag_analytics")
    con.sql("CREATE VIEW rag_analytics.qa_events AS "
            "SELECT * FROM read_parquet('tests/fixtures/qa_events/*.parquet')")  # WHY: same table name
    return con.sql(duck_sql).df()
```
The view trick maps the BigQuery table name onto local files, so the SQL text never changes.
⚠️ Transpile once in CI and **read** the generated SQL when a test fails: a function sqlglot cannot map is passed through and fails in DuckDB, which is exactly the early warning you want.

## 3. The portable subset
| Prefer (works in both after transpiling) | Avoid or wrap (dialect-specific) |
|---|---|
| `DATE_TRUNC`, `DATE_SUB(..., INTERVAL n DAY)` | `APPROX_QUANTILES(x, 100)[OFFSET(95)]` |
| `COUNT`, `SUM`, `AVG`, `CASE`, `COALESCE` | Scripting (`DECLARE`, `BEGIN ... END`) |
| `QUALIFY ROW_NUMBER() OVER (...)` | `ML.PREDICT`, `VECTOR_SEARCH` |
| CTEs (`WITH ... AS`) | `INFORMATION_SCHEMA.JOBS` (BigQuery only) |
| Explicit casts (`CAST(x AS INT64)`) | Implicit type coercion |

❌ A p95 dashboard query built on `APPROX_QUANTILES`: no exact equivalent, and approximate results differ between engines.
✅ Keep the engine-specific part in one small file per backend (`p95.bigquery.sql`, `p95.duckdb.sql`) and a test that both return values within a tolerance on the fixture.
💡 Test **results**, not SQL text: a fixture with known rows and an expected output table (for example, abstention rate per topic = 0.25) catches logic errors in both engines.

```python
def test_gap_analysis():
    df = run("analytics/sql/abstention_by_topic.sql", backend="duckdb")
    row = df.set_index("topic").loc["billing"]
    assert row["questions"] == 8 and abs(row["abstention_rate"] - 0.25) < 1e-9   # WHY: fixture has 2 of 8
```

## 4. Looker Studio without surprises
Looker Studio is free, but every chart refresh sends a query to BigQuery.

| Rule | Why |
|---|---|
| Point charts at a **view or small aggregate table**, not the raw event table | Each chart reads only daily aggregates |
| Use the partition column as the report's date range dimension | Date controls become partition filters |
| Set data freshness (cache) to hours, not minutes | Fewer refresh queries |
| Keep `require_partition_filter` on raw tables | A misconfigured chart fails instead of scanning everything |
| Watch the bytes view from note 03 | The dashboard is usually the largest consumer |

```sql
CREATE OR REPLACE TABLE rag_analytics.daily_kpis
PARTITION BY day AS
SELECT DATE(ts) AS day, config, locale,
       COUNT(*) AS questions,
       AVG(CAST(abstained AS INT64)) AS abstention_rate,
       SUM(cost_usd) AS cost_usd
FROM rag_analytics.qa_events
WHERE DATE(ts) >= DATE_SUB(CURRENT_DATE(), INTERVAL 90 DAY)
GROUP BY day, config, locale;               -- WHY: a few KB that every chart reads instead of qa_events
```
⚠️ Looker Studio data sources run with the **owner's** credentials by default; sharing the report lets viewers spend your query quota. Share read-only and keep the aggregate table small.
Caso real: P3 rebuilds `daily_kpis` after each export and points every chart at it, keeping monthly query bytes far under the free terabyte.

## 5. What P3 M6b must prove
- [ ] `make analytics-test` runs every query in `analytics/sql/` on DuckDB against fixtures, in CI, with no GCP credentials.
- [ ] The same files run on BigQuery with `ANALYTICS_BACKEND=bigquery` and `maximum_bytes_billed` set.
- [ ] Dashboard shows freshness p50/p95, cost per answer and abstention by topic (gap analysis).
- [ ] Bytes billed this month (note 03 view) stay below 1% of the free tier.

---

## 🧠 Cheat Sheet
| Need | Use |
|---|---|
| Test analytics SQL for free | DuckDB over Parquet fixtures in CI |
| Same table names locally | `CREATE VIEW schema.table AS SELECT * FROM read_parquet(...)` |
| Dialect translation | `sqlglot.transpile(sql, read="bigquery", write="duckdb")` |
| Engine-specific function | One file per backend + a tolerance test |
| What to assert | Result rows from known fixtures, not SQL text |
| Dashboard source | Small aggregate table or view, partitioned |
| Dashboard cost | Date range on partition column; cache for hours |
| Shared report | Owner's credentials pay by default: share read-only |
| BigQuery runs | `maximum_bytes_billed` on every job |

## 🎤 Interview Angle
- **Trade-off:** keeping SQL portable limits you to a common subset and needs per-engine files for some functions, but every query is tested offline in CI for free.
- **30-second answer:** "My analytics SQL is written once in BigQuery dialect. In CI, sqlglot translates it to DuckDB, which runs it on Parquet fixtures with the same schema and asserts known results, with no cloud account. In production the same files run on BigQuery with a byte cap, and Looker Studio reads a small daily aggregate table, so the dashboard stays inside the free tier."

## 🔁 Recall
> [!question]- Why DuckDB for analytics tests?
> It runs in-process over the same Parquet files, needs no server or credentials, and costs nothing in CI.

> [!question]- What does sqlglot do, and where can it fail?
> It parses SQL and rewrites it into another dialect; functions with no equivalent pass through and fail in the target engine.

> [!question]- Why point Looker Studio at an aggregate table?
> Every chart refresh is a billed query; a small partitioned aggregate reads KB instead of the raw events.

> [!question]- What should an analytics test assert?
> The result rows for a fixture with known contents, not the SQL text.

> [!question]- Who pays when a viewer refreshes a shared Looker Studio report?
> By default the data source runs with the owner's credentials, so the owner's quota pays.

## References
- [DuckDB docs: Reading Parquet files](https://duckdb.org/docs/data/parquet/overview)
- [sqlglot on GitHub](https://github.com/tobymao/sqlglot)
- [Looker Studio: Connect to BigQuery](https://cloud.google.com/looker/docs/studio/connect-to-google-bigquery)

⬅️ [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/04 - Ingestion - Load Jobs vs Storage Write API|04 Ingestion]] · 🧭 [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/00 - Welcome to BigQuery for ML|Course]] · 🛠️ P3 M6b
