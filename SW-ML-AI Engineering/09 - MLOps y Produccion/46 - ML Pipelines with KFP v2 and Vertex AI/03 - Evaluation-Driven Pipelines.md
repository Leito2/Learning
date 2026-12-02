# 🎯 03 - Evaluation-Driven Pipelines

A model that "looks better" on one run can be noise, and a prompt change can fix one case and break ten. An evaluation-driven pipeline decides with numbers: it evaluates the candidate against the current champion, passes a gate, and only then moves the production pointer.

## 🎯 Objectives
- Design the loop: trigger → evaluate → compare → retrain or re-prompt → gate → promote.
- Choose a gate type and set thresholds that resist noise.
- Compare champion and challenger with a paired bootstrap interval.
- Use MLflow runs and registry aliases so promotion and rollback are one pointer move.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    TR[Trigger] -->|drift alert, new labels, schedule| EV[Evaluate champion<br/>on fresh eval set]
    EV -->|metrics below target| AC[Decide action]
    EV -->|metrics fine| STOP[Stop: no-op]
    AC -->|model problem| RT[Retrain]
    AC -->|prompt problem| RP[Re-prompt]
    RT -->|challenger| GT[Gate: compare<br/>vs champion]
    RP -->|challenger| GT
    GT -->|pass| PR[Promote:<br/>move alias]
    GT -->|fail| LOG[Log and keep champion]
    PR -->|runs, metrics, versions| ML[(MLflow)]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class GT,PR key
```

> [!info] Estado 2026
> MLflow 3.x is current: registered-model **aliases** (`@champion`) replace the deprecated stages (`Staging`/`Production`), and MLflow 3 adds a Prompt Registry with versions and aliases for GenAI apps. Vertex AI has its own Model Registry and Experiments; this course keeps MLflow so the same loop runs locally and in the cloud. Verified: 2026-12.

---

## 1. The loop and its triggers
The pipeline does not run "because it is Monday". It runs because something says quality may have changed.

| Trigger | Source | Example |
|---|---|---|
| Drift alert | Evidently report on production inputs | Feature distribution of `amount` shifted |
| New labels | Human review or judge verdicts arrive | 500 newly judged requests in P2 |
| Code change | A new prompt or model version in Git | PR changes the router prompt |
| Schedule | Safety net only | Weekly run if nothing else fired |

The first step always re-evaluates the **current champion** on the **fresh** eval set. If the champion is still above target, the loop stops: retraining a healthy model only adds risk.
Caso real: P2 triggers the loop when 500 new judged requests arrive, not on a timer.

## 2. Decide the action: retrain or re-prompt
| Symptom | Likely cause | Action |
|---|---|---|
| Errors grow on new input patterns, model features drifted | Data shift | **Retrain** the decision model on the new window |
| LLM answers break format or miss a new rule | Instruction gap | **Re-prompt**: new prompt version, same model |
| Both models fine, latency or cost broke | Infra | Neither: alert, no promotion |
| Metrics moved inside the noise band | Noise | No-op |

```python
@dsl.component(base_image="python:3.11-slim")
def decide_action(acc: float, target: float, drift_share: float,
                  format_errors: float) -> str:
    if acc >= target:
        return "none"                                 # WHY: healthy champion, do nothing
    if drift_share > 0.3:
        return "retrain"                              # WHY: >30% of features drifted: data problem
    if format_errors > 0.02:
        return "reprompt"                             # WHY: output contract broken: instruction problem
    return "retrain"
```
Both `retrain` and `reprompt` steps receive the action and no-op when it is not theirs, which keeps the graph portable to `kfp.local` (note 02).

## 3. The family: kinds of quality gates
| Gate | Rule | Weakness |
|---|---|---|
| Absolute threshold | `acc >= 0.90` | Ignores whether the champion is better |
| **Champion vs challenger** | Challenger not worse than champion by more than a margin, with a confidence interval | Needs a paired eval set and enough samples |
| Slice gate | Every important segment passes (country, intent, language) | More rules to maintain |
| Guardrail metrics | p95 latency, cost per request, toxicity stay under limits | Says nothing about quality alone |
| Human sign-off | A reviewer approves the diff report | Slow; use for high-risk changes only |

In practice a gate is a **combination**: champion vs challenger on the main metric, plus slice and guardrail checks.

## 4. Champion vs challenger with a paired bootstrap
Both models answer the **same** eval items, so compare per-item differences, not two averages.

$$\Delta_i = s^{\text{chal}}_i - s^{\text{champ}}_i, \qquad \text{pass if } \operatorname{CI}_{95}^{\text{low}}(\bar\Delta) > -m$$

```python
import numpy as np

def gate(champ: np.ndarray, chal: np.ndarray, margin: float = 0.01,
         n_boot: int = 2000, seed: int = 7) -> tuple[bool, float]:
    rng = np.random.default_rng(seed)
    delta = chal - champ                               # WHY: paired: same items, per-item difference
    idx = rng.integers(0, len(delta), (n_boot, len(delta)))
    means = delta[idx].mean(axis=1)                    # WHY: resample items, keep the pairing
    low = float(np.percentile(means, 2.5))
    return low > -margin, low                          # WHY: non-inferiority: not worse than margin

champ = np.random.default_rng(0).binomial(1, 0.88, 800)
chal = np.random.default_rng(1).binomial(1, 0.90, 800)
print(gate(champ, chal))          # -> (True, -0.00875): not worse by 1 point, yet the CI still crosses 0
```
¡Sorpresa! With 200 items, a 2-point gain is often inside the noise: the interval crosses zero. Gate on the interval, never on "the mean went up".
⚠️ The eval set must not overlap the retraining data, or the challenger is graded on questions it has already seen.
💡 Use a **non-inferiority** gate (`> -margin`) for changes that bring other benefits (cheaper model, shorter prompt); use **superiority** (`> 0`) when the only point of the change is quality.
Caso real: P2's `judgekit gate` uses this rule on judge verdicts before Laya or the router prompt is promoted.

## 5. MLflow: runs, aliases and rollback
```python
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")       # WHY: same server locally and in the cloud test
with mlflow.start_run(run_name="challenger-2026-12-02") as run:
    mlflow.log_params({"action": "retrain", "eval_set": eval_uri})
    mlflow.log_metrics({"acc": 0.902, "ci_low": -0.004, "p95_ms": 41})
    info = mlflow.sklearn.log_model(clf, name="model",
                                    registered_model_name="laya")   # WHY: creates version N

client = MlflowClient()
v = info.registered_model_version                     # WHY: get_latest_versions is deprecated with stages
if passed:
    client.set_registered_model_alias("laya", "champion", v)   # WHY: promotion = move one pointer
# rollback: set the alias back to the previous version; serving loads "models:/laya@champion"
```
⚠️ Serving must load `models:/laya@champion`, never a hard-coded version, or promotion changes nothing.
💡 Keep the previous champion's version number in the run's params: rollback becomes one call.
Caso real: P2 serves `laya@champion`; a failed canary moves the alias back in seconds.

---

## 🧠 Cheat Sheet
| Step | Rule of thumb |
|---|---|
| Trigger | Drift, new labels or a code change; schedule only as a safety net |
| First step | Re-evaluate the champion on fresh data; stop if healthy |
| Action | Data shift → retrain; instruction gap → re-prompt; infra → alert |
| Gate | Champion vs challenger CI + slices + guardrails |
| Comparison | Paired bootstrap on per-item differences |
| Eval data | Never overlaps training data |
| Promote | Move the MLflow alias `@champion` |
| Rollback | Move the alias back |

## 🎤 Interview Angle
- **Trade-off:** a strict gate blocks good changes when samples are few; a loose one ships noise. Size the eval set for the effect you care about, and gate on the interval.
- **30-second answer:** "My pipeline re-evaluates the champion on fresh data when drift or new labels arrive. If quality dropped, it decides to retrain or re-prompt, then compares the challenger with the champion on the same items using a paired bootstrap, plus slice and latency checks. Promotion moves an MLflow alias, so rollback is one call."

## 🔁 Recall
> [!question]- Why re-evaluate the champion first?
> If it is still healthy, the loop stops; retraining a good model only adds risk.

> [!question]- Why a paired comparison?
> Both models answer the same items, so per-item differences remove item difficulty from the noise.

> [!question]- When is a non-inferiority gate the right one?
> When the challenger brings another benefit (cost, latency) and only needs to be not worse by a margin.

> [!question]- How do you promote and roll back with MLflow?
> Move the `@champion` alias to the new version, or back to the old one; serving loads the alias.

## References
- [MLflow docs: Model Registry aliases](https://mlflow.org/docs/latest/ml/model-registry/)
- [MLflow docs: Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/)
- [Efron and Tibshirani: An Introduction to the Bootstrap](https://doi.org/10.1201/9780429246593)

⬅️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/02 - Running Pipelines Locally|02 Running Pipelines Locally]] · ➡️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/04 - Vertex AI Pipelines in Production|04 Vertex AI Pipelines]] · 🧭 [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/00 - Welcome to ML Pipelines with KFP v2 and Vertex AI|Course]] · 🛠️ P2 M7b
