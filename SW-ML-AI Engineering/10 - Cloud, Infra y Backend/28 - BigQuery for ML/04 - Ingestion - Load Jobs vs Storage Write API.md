# 📥 04 - Ingestion - Load Jobs vs Storage Write API

Getting data into BigQuery can be free or surprisingly expensive, and the difference is the API you pick. Batch files through load jobs cost nothing; row-by-row streaming through the legacy API costs from the first byte. The Storage Write API sits in between: near real time, exactly-once when you need it, with a free monthly allowance.

## 🎯 Objectives
- Choose between load jobs, the Storage Write API and the legacy streaming API.
- Load Parquet with an explicit schema and safe write dispositions.
- Write events with the Storage Write API default and committed streams.
- Define datasets and tables in Terraform with partitioning and least-privilege access.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    PG[(Postgres<br/>qa_log, eval_runs)] -->|exporter every N min| PQ[Parquet files]
    PQ -->|load job, free| BQ[(BigQuery<br/>rag_analytics)]
    SP[Spark foreachBatch] -->|freshness events| SW[Storage Write API]
    SW -->|default stream, seconds| BQ
    TF[Terraform] -->|dataset, tables, SA| BQ
    BQ -->|SQL| LS[Looker Studio]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class PQ,SW key
```

> [!info] Estado 2026
> Batch load jobs on the shared slot pool are free. The **Storage Write API** is the recommended streaming path: the first 2 TiB per month are free, then it is billed per GiB; the legacy `insertAll` (`tabledata.insertAll`) streaming API is billed from the first byte and is not recommended for new code. The Python packages are `google-cloud-bigquery` (loads, queries) and `google-cloud-bigquery-storage` (Write API). Check quotas and prices on the official pages before relying on them. Verified: 2026-12.

---

## 1. The family: ways to get data in
| Path | Latency | Cost | Use it when |
|---|---|---|---|
| **Load job** | Minutes | Free (shared slots) | Periodic batches of files: Parquet, Avro, ORC, CSV, JSON |
| Storage Write API, default stream | Seconds | Free up to 2 TiB/month | Events that must appear quickly; at-least-once is fine |
| Storage Write API, committed stream | Seconds | Same | Exactly-once with offsets |
| Storage Write API, pending stream | At commit | Same | Atomic batch: all rows appear together or none |
| Legacy `insertAll` | Seconds | Billed from the first byte | Old code only |
| External table / BigLake | Query time | Bytes scanned at the source | Data that must stay in Cloud Storage |

💡 Default to load jobs. Add the Write API only for the table whose freshness is a product metric.
Caso real: P3 loads `qa_events` and `eval_results` with load jobs every few minutes, and only `freshness_events` uses the Write API.

## 2. Load jobs: Parquet with an explicit schema
```python
from google.cloud import bigquery

client = bigquery.Client()
job_config = bigquery.LoadJobConfig(
    source_format=bigquery.SourceFormat.PARQUET,           # WHY: typed, compressed, columnar
    write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
    schema_update_options=[bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION],  # WHY: new columns ok
    time_partitioning=bigquery.TimePartitioning(field="ts"),
)
job = client.load_table_from_uri(
    "gs://p3-exports/qa_events/dt=2026-12-02/*.parquet",    # WHY: one folder per export window
    "rag_analytics.qa_events", job_config=job_config)
job.result()                                               # WHY: raises on schema or format errors
print(job.output_rows)                                     # -> 4123
```
❌ CSV with `autodetect=True` in production: a column that looks like an integer today becomes a `STRING` error tomorrow.
✅ Parquet carries its own types; for CSV or JSON, pass an explicit schema.
⚠️ Load jobs have per-table daily limits (on the order of 1,500 loads per table per day). A load every minute fits; one per event does not: batch the files.
💡 Make the exporter idempotent: write each window to its own path and record the last exported id, so a retry does not load the same rows twice.

| Write disposition | Effect |
|---|---|
| `WRITE_APPEND` | Adds rows (default for event logs) |
| `WRITE_TRUNCATE` | Replaces the table or the target partition (`table$20261202`) |
| `WRITE_EMPTY` | Fails if the table has data (one-time backfills) |

## 3. Storage Write API: streams and guarantees
| Stream type | Rows visible | Guarantee | Typical use |
|---|---|---|---|
| **Default** | Immediately | At-least-once (duplicates possible on retry) | Event logs with an event id for dedup |
| Committed | Immediately | Exactly-once if you send offsets | Counters, money |
| Pending | When the stream is committed | Atomic batch | All-or-nothing loads |
| Buffered | When flushed | Row-level control | Rare, advanced |

```python
from google.cloud.bigquery_storage_v1 import BigQueryWriteClient, types
from google.cloud.bigquery_storage_v1.writer import AppendRowsStream
# freshness_pb2 is generated from a .proto that mirrors the table schema
from freshness_pb2 import FreshnessEvent

client = BigQueryWriteClient()
parent = client.table_path("p3-final-test", "rag_analytics", "freshness_events")
stream_name = f"{parent}/streams/_default"                   # WHY: default stream, no create/commit
template = types.AppendRowsRequest(write_stream=stream_name)
# (attach the proto schema to template.proto_rows.writer_schema once)
stream = AppendRowsStream(client, template)

rows = types.ProtoRows(serialized_rows=[FreshnessEvent(doc_id="d1", lag_ms=840).SerializeToString()])
req = types.AppendRowsRequest(proto_rows=types.AppendRowsRequest.ProtoData(rows=rows))
stream.send(req).result()                                    # WHY: wait for the ack before moving on
```
⚠️ The default stream is **at-least-once**: a retried append can write a row twice. Carry an `event_id` and deduplicate in the query (`QUALIFY ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY ts) = 1`).
💡 The Write API speaks protobuf: generate the message from the table schema once and keep it under version control, like the contracts in [[10 - Cloud, Infra y Backend/49 - gRPC for ML Services in Python/01 - Protocol Buffers and Contract-First APIs|gRPC note 01]].
Caso real: P3 sends freshness events from Spark's `foreachBatch` through the default stream; the dashboard deduplicates by `event_id`.

## 4. Terraform: dataset, table and identity
```hcl
resource "google_bigquery_dataset" "rag" {
  dataset_id = "rag_analytics"
  location   = "US"                                   # WHY: same location as the export bucket
}
resource "google_bigquery_table" "qa_events" {
  dataset_id               = google_bigquery_dataset.rag.dataset_id
  table_id                 = "qa_events"
  deletion_protection      = true                     # WHY: terraform destroy cannot drop history
  require_partition_filter = true
  time_partitioning {
    type          = "DAY"
    field         = "ts"
    expiration_ms = 90 * 24 * 3600 * 1000              # WHY: 90-day retention
  }
  clustering = ["locale", "config"]
  schema     = file("${path.module}/schemas/qa_events.json")
}
resource "google_bigquery_dataset_iam_member" "writer" {
  dataset_id = google_bigquery_dataset.rag.dataset_id
  role       = "roles/bigquery.dataEditor"              # WHY: write to this dataset only
  member     = "serviceAccount:${google_service_account.analytics.email}"
}
```
The same service account also needs `roles/bigquery.jobUser` on the project to run load and query jobs.
⚠️ Keep the schema in a JSON file in the repo: Terraform, the exporter and the DuckDB tests (note 05) read the same definition.

---

## 🧠 Cheat Sheet
| Need | Choose |
|---|---|
| Batches of files every few minutes | Load job (free), Parquet |
| Events visible in seconds | Storage Write API, default stream + `event_id` dedup |
| Exactly-once | Committed stream with offsets |
| All-or-nothing batch | Pending stream |
| New code that streams | Never legacy `insertAll` |
| Schema | Explicit; `ALLOW_FIELD_ADDITION` for evolution |
| Rerun one day | `WRITE_TRUNCATE` on the partition decorator |
| Infra | Terraform dataset + table + dataset-level IAM |

## 🎤 Interview Angle
- **Trade-off:** load jobs are free but minutes behind; the Write API gives seconds of latency with a free allowance but needs protobuf schemas and dedup.
- **30-second answer:** "I load batches as Parquet with load jobs, which are free, and use the Storage Write API default stream only for events whose freshness matters, deduplicating by event id because it is at-least-once. Tables, partitioning and a dataset-scoped service account live in Terraform, with the schema file shared by the exporter and the tests."

## 🔁 Recall
> [!question]- Which ingestion path is free?
> Batch load jobs; the Storage Write API is free up to a monthly allowance; legacy `insertAll` is billed from the first byte.

> [!question]- Why deduplicate rows written through the default stream?
> It is at-least-once: a retried append can write the same row twice.

> [!question]- How do you reload a single day safely?
> Load with `WRITE_TRUNCATE` into the partition decorator (`table$YYYYMMDD`).

> [!question]- Why not `autodetect` in production?
> Types can change between files; an explicit schema or Parquet keeps them stable.

## References
- [BigQuery docs: Loading Parquet data](https://cloud.google.com/bigquery/docs/loading-data-cloud-storage-parquet)
- [BigQuery docs: Storage Write API](https://cloud.google.com/bigquery/docs/write-api)
- [Terraform: google_bigquery_table](https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/bigquery_table)

⬅️ [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/03 - Partitioning, Clustering and Cost Control|03 Partitioning and Cost]] · ➡️ [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/05 - Portable Analytics - DuckDB, sqlglot and Looker Studio|05 Portable Analytics]] · 🧭 [[10 - Cloud, Infra y Backend/28 - BigQuery for ML/00 - Welcome to BigQuery for ML|Course]] · 🛠️ P3 M6b
