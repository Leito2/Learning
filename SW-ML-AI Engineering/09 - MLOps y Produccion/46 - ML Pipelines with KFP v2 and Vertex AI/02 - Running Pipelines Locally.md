# 💻 02 - Running Pipelines Locally

Every Vertex AI run costs money and minutes. `kfp.local` runs the same components on your laptop in seconds, for free, so the cloud only sees pipelines that already work. The catch: local mode is a test harness, not a full backend, and the design has to respect what it does not do.

## 🎯 Objectives
- Run components and whole pipelines with `kfp.local` and choose the right runner.
- Know what local execution does not support, and design around it.
- Use MinIO (or any S3-compatible store) for versioned datasets and promoted models.
- Record lineage locally with content hashes and a run manifest.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    D[Driver script] -->|kfp.local.init| R[DockerRunner]
    R -->|one container per step| C[Components]
    C -->|artifacts| PR[(pipeline_root<br/>local folder)]
    C -->|read dataset by hash<br/>write promoted model| S3[(MinIO / S3 API)]
    C -->|manifest.json| PR
    PR -->|inspect, then compile| Y[(pipeline.yaml)]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class R,S3 key
```

> [!info] Estado 2026
> `kfp.local` ships inside the KFP SDK 2.x (no cluster). Official docs: full support for sequential and nested pipelines; **no `dsl.Condition`/`dsl.If`, `dsl.ParallelFor` or `dsl.ExitHandler` yet; no caching or retries**; outputs go to a local `pipeline_root`. MinIO's community edition is in maintenance mode since late 2025 (existing images still run; SeaweedFS and Garage are S3-compatible alternatives), so code only talks to the S3 API. Verified: 2026-12.

---

## 1. The family: where a KFP pipeline can run
| Runner | What it is | Use it when |
|---|---|---|
| `SubprocessRunner` | Runs lightweight components as local processes, in a venv by default | No Docker available (some notebooks); lightweight components only |
| **`DockerRunner`** | One container per step, `pipeline_root` mounted inside | The default for real work: runs lightweight, containerized and container components |
| KFP on a local cluster (kind) | The full backend: UI, caching, conditions | You need conditions or the UI locally; costs RAM (heavy on 8 GB) |
| Vertex AI Pipelines | Serverless managed backend | The real run (note 04) |

`DockerRunner` executes the same images Vertex will run, so "works locally" means "same container, same command". `SubprocessRunner` only proves the Python logic.

## 2. Running a component and a pipeline
```python
from kfp import local
from kfp.local import DockerRunner

local.init(runner=DockerRunner(), pipeline_root="./local_outputs",
           raise_on_error=True)                       # WHY: fail loud on the first broken step

task = train(data=dataset_artifact, max_depth=5)     # WHY: a component call runs it NOW
print(task.outputs["Output"])                         # -> 0.912 (the float return value)
print(task.outputs["model"].path)                     # -> ./local_outputs/train-.../model

run = train_and_gate(data_uri="s3://datasets/eval/v3", max_depth=5, threshold=0.85)
# WHY: calling the @dsl.pipeline function runs every step in order, locally
```
¡Sorpresa! There is no "submit": in local mode a call executes immediately and blocks. The same `train_and_gate` function is later compiled and submitted to Vertex without changes.
💡 Open `./local_outputs` after a run: every artifact is a real file you can load in a notebook. That is the fastest debug loop KFP has.

## 3. What local mode does not do, and the workaround
| Not supported locally | Portable workaround |
|---|---|
| `dsl.If` / `dsl.Condition` | Put the decision **inside** a component: `promote(passed, model)` that no-ops when `passed` is false. Works locally and on Vertex |
| `dsl.ParallelFor` | Loop in the driver script locally; keep `ParallelFor` for the cloud version, or a component that loops internally |
| `dsl.ExitHandler` | `try/finally` in the driver locally |
| Caching | Nothing to fix: every local run recomputes; keep steps small so it stays fast |
| Retries | `raise_on_error=True` and rerun |
| Remote artifact store | Artifacts stay in `pipeline_root`; datasets and promoted models go to S3 through your own code (section 4) |

❌ A pipeline that only works on Vertex because the gate is a `dsl.If`: you cannot test the promotion path for free.
✅ A gate component that returns `passed` and a `promote` component that checks it: same graph everywhere.
Caso real: P2's quality loop uses the in-component gate so CI can run the whole loop with `DockerRunner`.

## 4. MinIO as S3: versioned datasets and models
```bash
docker run -d --name minio -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=dev -e MINIO_ROOT_PASSWORD=dev-password-123 \
  -v minio-data:/data quay.io/minio/minio server /data --console-address ":9001"
```
```python
import hashlib, os, s3fs                                   # pip install s3fs

fs = s3fs.S3FileSystem(key=os.environ["S3_KEY"], secret=os.environ["S3_SECRET"],
                       client_kwargs={"endpoint_url": os.environ["S3_ENDPOINT"]})  # WHY: MinIO locally, GCS/S3 later

def put_versioned(local_path: str, prefix: str) -> str:
    digest = hashlib.sha256(open(local_path, "rb").read()).hexdigest()[:16]
    uri = f"{prefix}/sha256={digest}/{os.path.basename(local_path)}"   # WHY: same bytes -> same key
    if not fs.exists(uri):
        fs.put(local_path, uri)                                         # WHY: immutable; never overwrite
    return uri                                                          # -> datasets/eval/sha256=9f2c.../eval.parquet
```
⚠️ Never pass credentials as pipeline parameters: they end up in the compiled YAML and the run metadata. Read them from environment variables (locally) or a service account (Vertex).
💡 Content-addressed keys give dataset versioning without extra tools: the hash **is** the version, and "which data made this model" becomes a string comparison.
Caso real: P2 stores the judged eval set as `datasets/eval/sha256=<hash>/eval.parquet` and passes only that URI to the pipeline.

## 5. Lineage without a backend: the run manifest
Locally there is no metadata store, so each run writes a small manifest as an artifact.

```python
@dsl.component(base_image="python:3.11-slim")
def manifest(dataset_uri: str, model_uri: str, accuracy: float,
             git_sha: str, out: Output[Artifact]):
    import json, datetime
    record = {"dataset": dataset_uri, "model": model_uri, "accuracy": accuracy,
              "git_sha": git_sha,                             # WHY: which code
              "created": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with open(out.path, "w") as f:
        json.dump(record, f, indent=2)                        # WHY: one file answers "what made this?"
```
On Vertex the same lineage appears in Vertex ML Metadata automatically; the manifest keeps it portable and easy to diff in Git or MLflow (note 03).

---

## 🧠 Cheat Sheet
| Question | Answer |
|---|---|
| Default runner | `DockerRunner` (all component types, same images as the cloud) |
| No Docker | `SubprocessRunner` (lightweight components only, venv by default) |
| Where are outputs | `pipeline_root` (default `./local_outputs`) |
| Conditions locally | Decision inside a component, not `dsl.If` |
| Loops locally | Driver loop, or a looping component |
| Caching locally | None: every run recomputes |
| Dataset version | Content hash in the S3 key, immutable objects |
| Secrets | Environment variables or service account, never parameters |
| Lineage locally | `manifest.json` artifact: dataset, model, metric, git sha |

## 🎤 Interview Angle
- **Trade-off:** `kfp.local` is free and fast but is not a full backend (no conditions, loops, caching). Designing the graph around those gaps keeps one pipeline that runs everywhere.
- **30-second answer:** "I develop KFP pipelines with `kfp.local` and the `DockerRunner`, so each step runs the same image it will run on Vertex. Local mode has no conditions or caching, so gates are components, not `dsl.If`. Datasets live in an S3-compatible store with content-hash keys, and each run writes a manifest, so I can always say which data and code produced a model."

## 🔁 Recall
> [!question]- Which runner runs container components?
> Only `DockerRunner`; `SubprocessRunner` runs lightweight Python components only.

> [!question]- Why put the promotion decision inside a component?
> `kfp.local` does not support `dsl.If`, so an in-component gate keeps the same graph testable locally and on Vertex.

> [!question]- What does a content-hash key give you?
> A free, immutable dataset version: same bytes give the same key, and lineage is a string comparison.

> [!question]- Where must credentials come from?
> Environment variables or the service account, never pipeline parameters (they are stored in the spec and metadata).

> [!question]- What does `.set_caching_options(True)` do in local mode?
> Nothing: local mode has no caching; it only matters on Kubeflow or Vertex.

## References
- [Kubeflow docs: Execute KFP pipelines locally](https://www.kubeflow.org/docs/components/pipelines/user-guides/core-functions/execute-kfp-pipelines-locally/)
- [KFP SDK reference: kfp.local](https://kubeflow-pipelines.readthedocs.io/en/stable/source/local.html)
- [s3fs documentation](https://s3fs.readthedocs.io/)

⬅️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/01 - KFP v2 Components and Artifacts|01 Components and Artifacts]] · ➡️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/03 - Evaluation-Driven Pipelines|03 Evaluation-Driven Pipelines]] · 🧭 [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/00 - Welcome to ML Pipelines with KFP v2 and Vertex AI|Course]] · 🛠️ P2 M7b
