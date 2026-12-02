# 🔁 00 - Welcome to ML Pipelines with KFP v2 and Vertex AI

A model or a prompt that was good last month can quietly get worse. An ML pipeline turns "evaluate, compare, retrain or re-prompt, promote" into code that runs the same way on a laptop and in the cloud. This course builds that loop with Kubeflow Pipelines v2 (KFP) and runs it on Vertex AI.

## 🎯 Objectives
- Explain what a pipeline adds over a script: typed steps, artifacts, caching and lineage.
- Choose KFP v2 over other orchestrators when the job is an ML workflow.
- Run the same compiled pipeline locally (free) and on Vertex AI Pipelines (pay per run).
- Design an evaluation-driven pipeline with a quality gate before promotion.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    N1[01 Components<br/>and artifacts] -->|compile| Y[(pipeline.yaml)]
    Y -->|kfp.local| N2[02 Run locally]
    N2 -->|add a quality gate| N3[03 Evaluation-driven<br/>pipelines]
    Y -->|same file| N4[04 Vertex AI<br/>Pipelines]
    N3 -->|apply| N5[05 Bridge:<br/>the quality loop]
    N4 -->|apply| N5
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class Y,N3 key
```

> [!info] Estado 2026
> KFP SDK 2.x is the only maintained line (2.18 in late 2026); SDK and backend share the same X.Y version since 2.14. The v1 SDK is legacy, with an official migration guide. `kfp.local` runs components and sequential pipelines without a cluster (subprocess or Docker), but without conditions, loops or caching. Vertex AI Pipelines runs the compiled KFP YAML serverless, and Google Cloud Pipeline Components add ready-made Vertex steps. Verified: 2026-12.

## 🧭 The family: ways to orchestrate a workflow
| Option | What it is | Use it when |
|--------|------------|-------------|
| **KFP v2** | ML pipelines as containerized steps with typed artifacts, caching and lineage; one YAML runs locally, on Kubeflow or on Vertex | Train, evaluate and promote models or prompts, with a record of which data made which result |
| Airflow | Scheduler for data DAGs (ETL, batch jobs) | Moving and transforming data on a schedule |
| Temporal | Durable workflows that survive crashes and wait for days | Long processes with retries and human approval (see [[09 - MLOps y Produccion/33 - Temporal for ML Pipelines/00 - Welcome to Temporal for ML Pipelines\|Temporal]]) |
| Dagster / Prefect | Python-native data orchestration; Dagster centers on data assets | Data platforms in pure Python |
| Script + cron | One process, no lineage | A single step that nobody needs to audit |

## 📖 Glossary
| Term | Meaning |
|------|---------|
| **Pipeline** | A graph of steps; KFP compiles it to one YAML file (the pipeline spec) |
| **Component** | One step: a Python function or a container with typed inputs and outputs |
| **Lightweight component** | A Python function that KFP runs inside a base image |
| **Container component** | A step defined by your own image and command |
| **Parameter** | A small typed value passed between steps (`str`, `float`, `dict`) |
| **Artifact** | A file-backed output with a type (`Dataset`, `Model`, `Metrics`) stored in object storage |
| **Runner** | Where `kfp.local` executes steps: `SubprocessRunner` or `DockerRunner` |
| **MinIO** | Local object storage with the S3 API; holds versioned datasets and promoted models for free |
| **Lineage** | The record of which inputs and code produced each artifact |
| **Caching** | Skipping a step whose inputs did not change |
| **Quality gate** | A step that blocks promotion when metrics are below a threshold |
| **Vertex AI Pipelines** | Google Cloud's serverless runner for KFP pipelines, billed per run |
| **Service account** | The cloud identity a pipeline runs as; gets only the permissions it needs |

## 🗺️ The course
| # | Note | You will learn |
|---|------|----------------|
| 01 | KFP v2 Components and Artifacts | Lightweight and container components, typed artifacts, parameters, compile to YAML |
| 02 | Running Pipelines Locally | `kfp.local` runners, MinIO as S3, versioned datasets and lineage |
| 03 | Evaluation-Driven Pipelines | Evaluate → compare thresholds → retrain or re-prompt → gate → promote; MLflow |
| 04 | Vertex AI Pipelines in Production | Same YAML on Vertex, service accounts, step caching, cost per run in cents |
| 05 | Bridge to Project: The Quality Loop | Cheat sheet and the checklist for P2 M7b and P3 M7 |

Related: [[09 - MLOps y Produccion/26 - ML Platform Engineering/01 - Kubeflow|Kubeflow overview]] (the platform view this course narrows to Pipelines) · [[09 - MLOps y Produccion/18 - Experiment Tracking y Model Registry/01 - MLflow y Tracking de Experimentos|MLflow tracking]].

🛠️ **Applied in:** P2 `smart-request-router`, milestone M7b: a `quality-loop` pipeline (judgekit + Laya) on KFP local with MinIO; P3 `live-rag-platform`, milestone M7: `rag-quality-loop` with the same pattern. Vertex AI is the compiled, documented cloud path; the projects do not run it because it has no free tier.

➡️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/01 - KFP v2 Components and Artifacts|01 KFP v2 Components and Artifacts]]
