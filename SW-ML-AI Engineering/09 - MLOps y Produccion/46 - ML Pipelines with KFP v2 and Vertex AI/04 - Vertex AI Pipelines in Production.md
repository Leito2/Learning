# ☁️ 04 - Vertex AI Pipelines in Production

The YAML that passed locally is the deliverable; Vertex AI Pipelines runs it serverless, with caching, lineage and a UI, and bills per run. The work in this note is not the submit call. It is the identity it runs as, the images it pulls, and keeping each run in cents.

## 🎯 Objectives
- Submit a compiled KFP pipeline to Vertex AI with its own service account.
- Explain how step caching works, and when it silently returns stale results.
- Estimate the cost of a run and keep it in cents.
- Trigger runs from CI or events without long-lived keys.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    CI[GitHub Actions] -->|OIDC, no keys| WIF[Workload Identity<br/>Federation]
    WIF -->|submit PipelineJob| VX[Vertex AI Pipelines]
    Y[(pipeline.yaml)] -->|template_path| VX
    VX -->|runs steps as| SA[Runner service account]
    SA -->|pull images| AR[Artifact Registry]
    SA -->|read data, write artifacts| GCS[(Cloud Storage<br/>pipeline_root)]
    VX -->|lineage, metrics| MD[Vertex ML Metadata]
    VX -->|billing label per run| BQ[Billing export]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class VX,SA key
```

> [!info] Estado 2026
> Vertex AI Pipelines runs KFP v2 pipeline specs; the Python entry point is `google-cloud-aiplatform` (`aiplatform.PipelineJob`). Google's pricing examples charge **$0.03 per pipeline run** plus the compute and storage each step uses, and every run carries a billing label so its cost can be queried. Schedules are built in (`PipelineJob.create_schedule`). Verified: 2026-12.

---

## 1. Same YAML, different runner
```python
from google.cloud import aiplatform

aiplatform.init(project="p3-final-test", location="us-central1",
                staging_bucket="gs://p3-pipelines")             # WHY: one region for jobs, bucket and images
job = aiplatform.PipelineJob(
    display_name="quality-loop",
    template_path="quality_loop.yaml",                        # WHY: the exact file tested with kfp.local
    pipeline_root="gs://p3-pipelines/root",                    # WHY: artifacts go here, not to MinIO
    parameter_values={"eval_uri": "gs://p3-data/eval/sha256=9f2c/eval.parquet",
                      "threshold": 0.85},
    enable_caching=True,
    labels={"project": "p3", "loop": "quality"},              # WHY: cost reports group by label
)
job.submit(service_account="kfp-runner@p3-final-test.iam.gserviceaccount.com")
```
¡Sorpresa! Without `service_account`, steps run as the Compute Engine default service account, which often has the broad Editor role. A bug in one component can then touch almost anything in the project.
💡 `job.submit()` returns at once; `job.run()` blocks until the pipeline ends. Use `submit` in CI and poll the state.
Caso real: P2 keeps a `submit_vertex.py` like this for `quality_loop.yaml`; only `pipeline_root`, data URIs and the service account differ from the local run. The projects document it but do not run it ($0 budget).

## 2. Identity: one service account per pipeline
| Who | Needs | Why |
|---|---|---|
| Runner SA (`kfp-runner`) | `roles/aiplatform.user` | Create the pipeline's jobs and metadata |
| Runner SA | Object read/write on the pipeline bucket only | Read datasets, write artifacts |
| Runner SA | `roles/artifactregistry.reader` on the repo | Pull component images |
| Submitter (CI identity) | `roles/aiplatform.user` + `roles/iam.serviceAccountUser` on `kfp-runner` | Start runs that act as the runner SA |

⚠️ Grant bucket access on the **bucket**, not the project. A runner that can read every bucket can leak data from other systems.
Caso real: the documented Terraform for the cloud path creates `kfp-runner` with these four bindings and nothing else.

## 3. The family: ways to start a run
| Trigger | How | Use it when |
|---|---|---|
| Manual submit | `job.submit()` from a laptop | First runs and debugging |
| Built-in schedule | `job.create_schedule(cron="0 6 * * 1")` | A safety-net run on a timer |
| Event | Pub/Sub message → Cloud Run function → submit | Drift alert or new labels start the loop (note 03) |
| **CI with Workload Identity Federation** | GitHub Actions gets a short-lived token through OIDC and submits | Every merged change to the pipeline or prompt runs the loop |

The CI path is the production default: no JSON key files in secrets, tokens last minutes, and the trigger is tied to a commit. It adds one-time setup (a workload identity pool and a provider bound to your repository).

## 4. Caching: free speed, silent staleness
Vertex reuses a step's outputs when the **component spec and all its inputs** are identical to a previous successful run.

❌ A step reads `gs://p3-data/eval/latest.parquet`. The file changed, the URI did not, so the step is cached and evaluates **old** data.
✅ Pass content-hash URIs (`.../sha256=<hash>/...`, note 02): new data means a new input, so the cache misses exactly when it should.

```python
promote_task = promote(passed=g.outputs["passed"], model=t.outputs["model"])
promote_task.set_caching_options(False)    # WHY: side effect (moves an MLflow alias); never skip it
```
⚠️ Disable caching on steps with side effects (promote, notify, write to a registry). A cached "promote" does nothing and reports success.
💡 Caching is the main cost lever: in a quality loop, unchanged data prep and training are skipped, and only evaluation and the gate run.

## 5. Cost per run, in cents
$$\text{cost} \approx \$0.03 + \sum_{\text{steps}} t_{\text{step}} \times p_{\text{machine}} + \text{storage}$$

```python
run_fee = 0.03
steps_min = {"load": 2, "evaluate": 4, "gate": 1, "promote": 1}   # minutes, training cached
price_per_hour = 0.15            # assumption: a small 4 vCPU machine; check your region's price
compute = sum(steps_min.values()) / 60 * price_per_hour
print(round(run_fee + compute, 3))   # -> 0.05: about 5 cents per run
```
| Lever | Effect |
|---|---|
| Caching + content-hash inputs | Skips unchanged steps |
| `set_cpu_limit` / `set_memory_limit` | Small machines for small steps |
| No GPU unless a step needs it | GPUs dominate the bill |
| GCS lifecycle rule on `pipeline_root` | Deletes old artifacts after N days |
| Budget alert + billing labels | You see the cost per loop, not a surprise |

⚠️ The numbers above are an estimate. Read the real cost of each run from the billing export, grouped by the run's billing label.
Caso real: P3 cancelled its Vertex run because there is no free tier; at about 5 cents a run, a portfolio demo would still cost well under a dollar.

## 6. When a run fails
| Symptom | Usual cause | Fix |
|---|---|---|
| `403` pulling an image | Runner SA lacks Artifact Registry reader | Grant it on the repository |
| `403` on a `gs://` path | No binding on that bucket | Grant object access on that bucket |
| Step pending for minutes | Quota or machine type not available in the region | Smaller machine or another region |
| Step "succeeds" in seconds with old output | Cache hit on a mutable input | Content-hash URI |
| Works locally, fails on Vertex | Component reads a local path or a local env var | Pass URIs as inputs; secrets from Secret Manager |

---

## 🧠 Cheat Sheet
| Topic | Rule |
|---|---|
| Submit | `aiplatform.PipelineJob(template_path=..., pipeline_root=gs://...)` |
| Identity | Dedicated runner SA; never the default Compute SA |
| Permissions | `aiplatform.user`, bucket-level object access, Artifact Registry reader |
| Images | Artifact Registry in the same region |
| CI | Workload Identity Federation, no JSON keys |
| Caching | On by default; content-hash inputs; off for side-effect steps |
| Cost | $0.03 per run + step compute + storage; labels and a budget alert |

## 🎤 Interview Angle
- **Trade-off:** Vertex removes cluster operations and adds per-run cost and GCP lock-in for the runner; the pipeline spec itself stays portable KFP.
- **30-second answer:** "I compile the pipeline once and submit the same YAML to Vertex AI from CI through Workload Identity Federation. Steps run as a dedicated service account with bucket-level access, pull images from Artifact Registry, and cache on content-hash inputs, with caching off for the promote step. Each run costs a few cents, and billing labels let me check it."

## 🔁 Recall
> [!question]- Why pass a service account to `job.submit()`?
> Otherwise steps run as the default Compute Engine SA, which usually has far more permissions than the pipeline needs.

> [!question]- When does caching return a wrong result?
> When a step reads mutable data through an unchanged input, such as a `latest` path.

> [!question]- Which steps should never be cached?
> Steps with side effects: promote, notify, write to a registry.

> [!question]- What makes a Vertex run cost more than cents?
> Long uncached steps, large machines and GPUs.

## References
- [Vertex AI docs: Run a pipeline](https://cloud.google.com/vertex-ai/docs/pipelines/run-pipeline)
- [Vertex AI docs: Understand pipeline run costs](https://docs.cloud.google.com/vertex-ai/docs/pipelines/understand-pipeline-cost-labels)
- [Google Cloud: Workload Identity Federation with deployment pipelines](https://cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines)

⬅️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/03 - Evaluation-Driven Pipelines|03 Evaluation-Driven Pipelines]] · ➡️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/05 - Bridge to Project - The Quality Loop|05 Bridge to Project]] · 🧭 [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/00 - Welcome to ML Pipelines with KFP v2 and Vertex AI|Course]] · 🛠️ P2 M7b (documented cloud path)
