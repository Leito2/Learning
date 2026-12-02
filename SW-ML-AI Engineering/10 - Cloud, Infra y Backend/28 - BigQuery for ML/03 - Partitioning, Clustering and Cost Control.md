# 💰 03 - Partitioning, Clustering and Cost Control

BigQuery bills on-demand queries by **bytes read**, not by rows returned or time spent. A careless `SELECT *` over a year of logs costs the same with or without `LIMIT 10`. Table design (partitions, clusters) and query guards decide whether an analytics layer stays inside the free tier.

## 🎯 Objectives
- Explain what BigQuery charges for, and which habits read fewer bytes.
- Design a table with time partitioning and clustering for a query pattern.
- Force cost safety with `require_partition_filter` and `maximum_bytes_billed`.
- Measure bytes per query and per month from `INFORMATION_SCHEMA.JOBS`.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    Q[SQL query] -->|dry run: bytes estimate| G{maximum_bytes_billed}
    G -->|over the cap| X[Fails, costs 0]
    G -->|under| P[Partition pruning<br/>WHERE on date column]
    P -->|only matching days| C[Cluster pruning<br/>filter on cluster keys]
    C -->|only matching blocks| COL[Columnar read<br/>only selected columns]
    COL -->|bytes billed| J[(INFORMATION_SCHEMA.JOBS)]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class P,G key
```

> [!info] Estado 2026
> On-demand queries cost about $6.25 per TiB scanned, and the first 1 TiB per month is free; the first 10 GiB of storage per month is free, and storage that is not modified for 90 days drops to about half price (long-term). The **sandbox** works without a card but expires tables after 60 days and has no streaming. Prices vary by region: check the pricing page before trusting any number. Verified: 2026-12.

---

## 1. What you pay for
| Action | Cost (on-demand) |
|---|---|
| Query | Bytes read from the **columns you reference**, in the partitions and blocks not pruned; minimum 10 MB per table per query |
| Same query again within ~24 h, data unchanged | Free (cached result) |
| Dry run | Free; returns the byte estimate |
| Table preview in the console | Free |
| Load jobs (batch files) | Free (note 04) |
| Storage | Active and long-term rates per GiB per month |

❌ `SELECT * FROM qa_events LIMIT 10`: reads every column of every partition. `LIMIT` cuts the output, not the scan.
✅ `SELECT ts, ttft_ms FROM qa_events WHERE DATE(ts) = CURRENT_DATE()`: two columns, one day.
¡Sorpresa! Columnar storage makes `SELECT *` the expensive habit: a wide text column such as `answer` can be 90% of a table's bytes.

## 2. Partitioning: skip whole days
A partitioned table is split into segments by a column; a filter on that column lets BigQuery skip whole partitions (pruning).

| Partition type | Key | Use it when |
|---|---|---|
| **Time-unit column** | `DATE`/`TIMESTAMP`/`DATETIME` column, by `HOUR`, `DAY`, `MONTH` or `YEAR` | Events with their own timestamp (most analytics) |
| Ingestion time | `_PARTITIONTIME`, set at load | The data has no reliable timestamp |
| Integer range | `INT64` column with start, end, interval | Ids or buckets (`customer_id` ranges) |

```sql
CREATE TABLE rag_analytics.qa_events (
  ts TIMESTAMP NOT NULL, locale STRING, config STRING,
  ttft_ms INT64, cost_usd NUMERIC, abstained BOOL, answer STRING)
PARTITION BY DATE(ts)                          -- WHY: dashboards always ask "last N days"
CLUSTER BY locale, config                      -- WHY: most filters and GROUP BYs use these
OPTIONS (
  require_partition_filter = TRUE,             -- WHY: a query without a date filter is rejected
  partition_expiration_days = 90               -- WHY: old partitions are deleted automatically
);
```
⚠️ Filter the partition column **directly**. `WHERE DATE(ts) >= '2026-11-01'` prunes; wrapping it in a function the planner cannot reverse (or comparing it to a subquery result) may scan everything.
💡 Keep partitions reasonably large: thousands of tiny hourly partitions add metadata overhead with no savings. Daily is the default choice for event logs.

## 3. Clustering: skip blocks inside a partition
Clustering sorts the data inside each partition by up to **4 columns**. Filters on those columns skip storage blocks.

| | Partitioning | Clustering |
|---|---|---|
| Granularity | Whole partitions | Blocks inside partitions |
| Columns | One | Up to 4, order matters |
| Cost known before the query | Yes (dry run is exact) | No (dry run is an upper bound) |
| Maintenance | None | Automatic re-clustering, free |
| Best for | Time filters | High-cardinality filters and `GROUP BY` |

¡Sorpresa! The dry run cannot see cluster pruning, so it often **overestimates** bytes on clustered tables; the bill is lower than the estimate.
Caso real: P3's `qa_events` is partitioned by day and clustered by `locale, config`, matching the dashboard filters.

![[10 - Cloud, Infra y Backend/28 - BigQuery for ML/assets/03-partition-pruning.svg|680]]
*One query, three levels of skipping: 90 daily partitions → 7 read; inside them only the `es` blocks; inside those only 2 columns.*

## 4. Guards: make expensive queries impossible
```python
from google.cloud import bigquery

client = bigquery.Client()
sql = """SELECT config, APPROX_QUANTILES(ttft_ms, 100)[OFFSET(95)] AS p95
         FROM rag_analytics.qa_events
         WHERE DATE(ts) >= DATE_SUB(CURRENT_DATE(), INTERVAL 7 DAY)
         GROUP BY config"""
dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
print(dry.total_bytes_processed)                     # -> 18874368 (18 MB estimate, free)
cfg = bigquery.QueryJobConfig(maximum_bytes_billed=100 * 1024**2)   # WHY: hard cap: 100 MB
rows = client.query(sql, job_config=cfg).result()    # WHY: over the cap -> error, nothing billed
```
| Guard | Where | Stops |
|---|---|---|
| `require_partition_filter` | Table option | Queries with no date filter |
| `maximum_bytes_billed` | Every job config | Any single query above the cap |
| Custom quota (bytes per day) | Project or user, in the console | A runaway script or dashboard |
| Budget alert | Billing account | Surprises at month end (alert only, does not stop spending) |

⚠️ A budget alert **does not cap** spending; it only emails. The caps that stop queries are `maximum_bytes_billed` and custom quotas.

## 5. Measure: bytes per query and per month
```sql
SELECT DATE(creation_time) AS day,
       ROUND(SUM(total_bytes_billed) / POW(1024, 3), 2) AS gib_billed,
       COUNT(*) AS queries
FROM `region-us`.INFORMATION_SCHEMA.JOBS_BY_PROJECT
WHERE creation_time >= TIMESTAMP_TRUNC(CURRENT_TIMESTAMP(), MONTH)
  AND job_type = 'QUERY'
GROUP BY day ORDER BY day;
```
💡 Turn this into a view and put it on the dashboard: P3's acceptance criterion is "bytes this month < 1% of the free tier".
Caso real: a Looker Studio chart that refreshes every few minutes is often the largest consumer; the view shows it within a day.

---

## 🧠 Cheat Sheet
| Habit | Rule |
|---|---|
| Select | Only the columns you need; never `SELECT *` on wide tables |
| `LIMIT` | Does not reduce bytes |
| Partition | By the event date, daily; filter it directly |
| Cluster | Up to 4 filter and group columns, most selective first |
| Force filters | `require_partition_filter = TRUE` |
| Cap | `maximum_bytes_billed` on every job |
| Estimate | Dry run (exact for partitions, upper bound with clusters) |
| Expire | `partition_expiration_days` |
| Measure | `INFORMATION_SCHEMA.JOBS_BY_PROJECT`, bytes billed per day |

## 🎤 Interview Angle
- **Trade-off:** partitioning and clustering cost nothing to maintain but lock in the query pattern; a dashboard that filters on another column gets no pruning.
- **30-second answer:** "BigQuery on-demand bills bytes read, so I design tables for the queries: partition by event date, cluster by the main filter columns, and require a partition filter. Every job sets `maximum_bytes_billed`, and a view over `INFORMATION_SCHEMA.JOBS` tracks bytes per day, which kept P3 far inside the free terabyte."

## 🔁 Recall
> [!question]- Does `LIMIT 10` make a query cheaper?
> No. On-demand billing counts bytes scanned; `LIMIT` only trims the output.

> [!question]- Partitioning vs clustering in one line?
> Partitioning skips whole segments by one column; clustering sorts inside them by up to 4 columns to skip blocks.

> [!question]- Why can a dry run overestimate on clustered tables?
> It cannot predict block pruning, so it reports an upper bound.

> [!question]- Which guard actually stops spending?
> `maximum_bytes_billed` per query and custom quotas; a budget alert only notifies.

## References
- [BigQuery docs: Introduction to partitioned tables](https://cloud.google.com/bigquery/docs/partitioned-tables)
- [BigQuery docs: Estimate and control costs](https://cloud.google.com/bigquery/docs/best-practices-costs)
- [BigQuery pricing](https://cloud.google.com/bigquery/pricing)

⬅️ [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/02 - BigQuery ML and GCP Ecosystem|02 BigQuery ML]] · ➡️ [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/04 - Ingestion - Load Jobs vs Storage Write API|04 Ingestion]] · 🧭 [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/00 - Welcome to BigQuery for ML|Course]] · 🛠️ P3 M6b
