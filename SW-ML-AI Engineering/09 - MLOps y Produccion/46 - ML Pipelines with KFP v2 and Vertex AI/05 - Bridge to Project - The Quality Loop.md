# 🛠️ 05 - Bridge to Project: The Quality Loop

This course ends in two repos. P2 `smart-request-router` builds `quality-loop` (milestone M7b): when quality drops, it retrains Laya or re-prompts the System 2 agent, gates the challenger and promotes it. P3 `live-rag-platform` builds `rag-quality-loop` (milestone M7) with the same pattern for RAG. Both run with `kfp.local`; Vertex AI stays a compiled, documented path because the projects keep a $0 budget.

## 🎯 Objectives
- Map every note of the course to a file or decision in P2 and P3.
- Build `quality-loop` so the same graph runs in `kfp.local` and could run on Vertex.
- Know exactly what to prove in the repo before M7b is done.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    T[Trigger: new judged<br/>batch or drift] -->|eval_uri by hash| E[evaluate_champion<br/>judgekit]
    E -->|metrics| D[decide_action]
    D -->|retrain| L[retrain_laya<br/>LoRA + feedback]
    D -->|reprompt| P[optimize_prompt<br/>System 2]
    L -->|challenger| G[gate<br/>paired bootstrap]
    P -->|challenger| G
    G -->|passed| PR[promote<br/>no cache]
    PR -->|alias production, previous| ML[(MLflow)]
    E -->|reports| S3[(MinIO<br/>versioned)]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class G,PR key
```

> [!info] Estado 2026
> Decisions in the repos (2026-10-06 and P3 §16): no SageMaker or AWS; evaluation jobs are own containers orchestrated with `kfp.local` (`DockerRunner`) over MinIO; **Vertex AI Pipelines is not executed** in P3's final test because it has no free tier. The compiled YAML and the submit script stay in the repo as the documented cloud path. Verified: 2026-12.

---

## 1. Course cheat sheet
| Note | The one idea to carry |
|---|---|
| 00 Welcome | A pipeline is typed steps compiled to one portable YAML |
| 01 Components | Parameters for small values, artifacts for files; imports inside lightweight components |
| 02 Local runs | `DockerRunner`; no `dsl.If`, loops or caching locally, so gates live inside components |
| 03 Evaluation-driven | Re-evaluate the champion first; paired bootstrap gate; promotion is an alias move |
| 04 Vertex | Dedicated service account, content-hash inputs, no cache on side effects, cents per run |

## 2. From the course to the repos
| Course concept | P2 `quality-loop` (M7b) | P3 `rag-quality-loop` (M7) |
|---|---|---|
| Trigger | New batch of judged requests, or Evidently drift | Faithfulness or Recall@5 drop in the eval run |
| Evaluate | `judgekit` judges + `judge_golden` subset | `judgekit` + NLI verifier |
| Action | Retrain Laya (LoRA with feedback) or optimize the System 2 prompt | Blue/green reindex with another chunking config, or a prompt variant |
| Gate | Paired bootstrap vs the current model, plus slices | Same rule on faithfulness and Recall@5 |
| Promote | MLflow alias `production`; the old version keeps `previous` | Swap the active index alias or the prompt version |
| Data | Eval sets in MinIO with object versioning and hash manifests | Same pattern |
| Cloud path | YAML + `submit_vertex.py` documented, not run | Same, not run ($0 budget, §16) |

⚠️ P2's plan still says its YAML runs on Vertex during P3's final test; P3 §16 cancelled that run. Keep the P2 README consistent with P3: "compiled for Vertex, executed with `kfp.local`".
💡 The alias names differ from note 03 (`champion`) on purpose: P2 uses `production` and `previous` so rollback is `set alias production -> previous`.

## 3. Repo layout to aim for (P2)
| File in `pipelines/quality_loop/` | Holds |
|---|---|
| `components.py` | `evaluate_champion`, `decide_action`, `retrain_laya`, `optimize_prompt`, `gate`, `promote` |
| `pipeline.py` | `@dsl.pipeline quality_loop`, without `dsl.If` (portable to `kfp.local`) |
| `run_local.py` | `kfp.local.init(DockerRunner())` + one run on an injected degradation |
| `submit_vertex.py` | The documented cloud path; not executed |
| `quality_loop.yaml` | Compiled spec; CI fails if it is stale |

## 4. Checklist: what M7b must prove
- [ ] `make quality-loop` runs the whole graph with `kfp.local` and `DockerRunner` on Docker Desktop (WSL2).
- [ ] An **injected degradation** (shifted batch or broken prompt) makes the loop choose the right action and produce a challenger.
- [ ] The gate uses the paired bootstrap; the report shows the interval, not only the means.
- [ ] A challenger that does not pass leaves `production` unchanged (tested).
- [ ] `promote` moves `production` and sets `previous`; rollback is one command (tested).
- [ ] Eval data is read by content hash from MinIO; each run writes `manifest.json` (dataset, model, metric, git sha).
- [ ] No credentials in parameters; MinIO keys come from environment variables.
- [ ] CI compiles `quality_loop.yaml` and fails if the committed file differs.
- [ ] The README states the measured "% of manual QA saved" and that Vertex is documented, not run.

## 5. Risks and plan B
| Risk | Plan B |
|---|---|
| `DockerRunner` unstable on Windows | `SubprocessRunner` for the lightweight components (P2 plan, risk table) |
| Retraining Laya too slow on 8 GB | Re-prompt path first; LoRA retrain on a small window or on Kaggle |
| Few judged items, wide intervals | Non-inferiority gate with a stated margin; report it honestly |

## 🎤 Interview Angle
- **Trade-off:** keeping the loop runnable in `kfp.local` (no `dsl.If`, no caching) costs some elegance, but every branch is tested for free and the YAML stays ready for Vertex.
- **30-second answer:** "In P2 a KFP pipeline evaluates the production router on fresh judged data. If quality drops, it retrains Laya or optimizes the agent's prompt, compares the challenger with a paired bootstrap, and promotes it by moving an MLflow alias, with a `previous` alias for rollback. It runs locally with `kfp.local` over versioned MinIO data; the same YAML is ready for Vertex AI."

## 🔁 Recall
> [!question]- Why is there no `dsl.If` in `quality-loop`?
> `kfp.local` does not support it; the gate and promote components decide internally, so the same graph runs locally and on Vertex.

> [!question]- What proves the loop works without a real incident?
> An injected degradation that triggers the right action and a test that a failing challenger leaves `production` unchanged.

> [!question]- Why is Vertex not executed in the projects?
> It has no free tier, and the projects keep a $0 budget; the compiled YAML and submit script document the path.

> [!question]- How does rollback work in P2?
> Set the `production` alias back to the version that `previous` points to.

## References
- P2 `smart-request-router/PLAN.md` §12 and milestone M7b · P3 `live-rag-platform/PLAN.md` §14 and §16
- [Kubeflow docs: Execute KFP pipelines locally](https://www.kubeflow.org/docs/components/pipelines/user-guides/core-functions/execute-kfp-pipelines-locally/)

⬅️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/04 - Vertex AI Pipelines in Production|04 Vertex AI Pipelines]] · 🧭 [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/00 - Welcome to ML Pipelines with KFP v2 and Vertex AI|Course]] · 🛠️ P2 M7b · P3 M7
