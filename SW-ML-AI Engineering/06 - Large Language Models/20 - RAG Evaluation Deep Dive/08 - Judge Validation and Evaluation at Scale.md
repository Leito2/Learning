# ⚖️ 08 - Judge Validation and Evaluation at Scale

An LLM judge is a measuring instrument, and an instrument nobody calibrated gives confident wrong numbers. Before a judge's scores can block a release, prove it agrees with humans; then run it over thousands of items without hitting rate limits or losing work when a run crashes. This is what `judgekit` (P2) does.

## 🎯 Objectives
- Validate a judge against human labels with Cohen's kappa, and explain why raw agreement misleads.
- Combine judges into a panel and escalate disagreements to a stronger judge or a human.
- Build an async runner with bounded concurrency, retries and resume.
- Gate releases only on judges that passed validation, and re-validate when the judge changes.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    H[60+ human labels] -->|compare| V{kappa >= 0.6?}
    J[Judge: model + prompt v3] -->|verdicts on same items| V
    V -->|no| FX[Fix prompt or<br/>change judge]
    FX -->|new version| J
    V -->|yes| R[Async runner<br/>semaphore + retries]
    R -->|checkpoint per item| CK[(results.jsonl)]
    R -->|panel disagrees| GD[Golden judge<br/>or human]
    CK -->|scores + CI| GT[Quality gate]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class V,GT key
```

> [!info] Estado 2026
> LLM-as-a-judge is standard in eval tooling (RAGAS, DeepEval, Langfuse, MLflow GenAI evaluation), and the practice has converged on three rules: validate against human labels with a chance-corrected agreement metric, prefer panels of smaller judges over one large judge for cost and bias (Verga et al., 2024, "PoLL"), and version the judge prompt like code. Agreement thresholds are conventions, not laws: kappa ≥ 0.6 ("substantial", Landis and Koch) is a common bar for gating. Verified: 2026-12.

---

## 1. The family: ways to measure judge agreement
| Measure | What it does | Use it when |
|---|---|---|
| Raw agreement | % of items where judge and human match | Never alone: it rewards predicting the majority class |
| **Cohen's kappa** | Agreement corrected for the agreement expected by chance, two raters | One judge vs one human reference on pass/fail or categories |
| Weighted kappa | Kappa where near-misses on an ordinal scale count partly | 1-5 rubric scores |
| Krippendorff's alpha | Many raters, missing labels, any scale | Several annotators who did not all label every item |
| Spearman correlation | Rank agreement of scores | Continuous scores where only the order matters |

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$
$p_o$ is observed agreement; $p_e$ is the agreement two raters would reach by chance given how often each says "pass".

## 2. Validating a judge: why 92% can fail
```python
def kappa(human: list[int], judge: list[int]) -> tuple[float, float]:
    n = len(human)
    p_o = sum(h == j for h, j in zip(human, judge)) / n
    p_e = sum((human.count(c) / n) * (judge.count(c) / n) for c in set(human) | set(judge))
    return p_o, (p_o - p_e) / (1 - p_e) if p_e < 1 else 0.0

human = [1] * 90 + [0] * 10                                  # 90 good answers, 10 bad
always_pass = [1] * 100
print(kappa(human, always_pass))                             # -> (0.90, 0.0)  ¡Sorpresa!
judge_v2 = [1] * 85 + [0] * 5 + [1] * 3 + [0] * 7            # catches 7 of the 10 bad ones
print(kappa(human, judge_v2))                                # -> (0.92, 0.59) below 0.6
```
¡Sorpresa! A judge that says "pass" to everything has 90% agreement and kappa 0: it has learned nothing. When most answers are good, raw agreement is almost meaningless.
⚠️ Report the confusion matrix next to kappa: the costly error for a gate is a judge that **passes bad answers** (3 of 10 here), not the overall number.
💡 Label at least 60 items, stratified so the rare class (bad answers) has enough examples; otherwise the kappa interval is too wide to trust (bootstrap it as in [[06 - Large Language Models/20 - RAG Evaluation Deep Dive/03 - Statistical Rigor - CI Paired Tests McNemar|note 03]]).
Caso real: P2 and P3 report the kappa of each judge against 60 human labels and only gate on judges with kappa ≥ 0.6.

## 3. Panels: several judges, one verdict
| Pattern | How | Trade-off |
|---|---|---|
| Single large judge | One strong model scores everything | Simple; costly; carries that model's biases |
| **Panel + majority vote** | 3 smaller judges from different model families vote | Cheaper and less self-preference bias; 3 calls per item |
| Panel + escalation | Unanimous items are final; split votes go to a golden judge or a human | Spends the expensive judge only where it matters |

```python
from collections import Counter

def panel_verdict(votes: dict[str, int]) -> tuple[int | None, bool]:
    counts = Counter(votes.values())
    label, n = counts.most_common(1)[0]
    unanimous = n == len(votes)
    return (label if n > len(votes) / 2 else None), not unanimous   # (verdict, escalate?)

print(panel_verdict({"gemma3-4b": 1, "qwen3-4b": 1, "llama3.2-3b": 0}))   # -> (1, True)
```
⚠️ Use judges from **different families**: three versions of one model share the same blind spots, and a judge from the same family as the generator tends to prefer its answers (self-preference, [[06 - Large Language Models/20 - RAG Evaluation Deep Dive/04 - LLM-as-Judge Bias - Position Verbosity Self-Preference|note 04]]).
Caso real: P2 sends split votes to `judge_golden` (Gemma 4 31B, free tier), which also gets validated with kappa.

## 4. The async runner: bounded concurrency, retries, resume
```python
import asyncio, hashlib, json, os, random
from openai import RateLimitError                     # or your client's 429 error

def key(item_id: str, judge: str, prompt_v: str) -> str:
    return hashlib.sha256(f"{item_id}|{judge}|{prompt_v}".encode()).hexdigest()[:16]

async def run(items, judge, prompt_v, call, out="results.jsonl", limit=8):
    done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()
    sem = asyncio.Semaphore(limit)                     # WHY: respect the provider's rate limit
    async def one(item):
        k = key(item["id"], judge, prompt_v)
        if k in done:
            return                                     # WHY: resume: skip finished work
        async with sem:
            for attempt in range(5):
                try:
                    verdict = await call(judge, prompt_v, item)
                    break
                except RateLimitError:
                    await asyncio.sleep(2 ** attempt + random.random())   # WHY: backoff + jitter
            else:
                raise RuntimeError(f"gave up on {item['id']}")          # WHY: never write a fake verdict
        with open(out, "a") as f:                      # WHY: append per item; a crash loses one call
            f.write(json.dumps({"key": k, "id": item["id"], **verdict}) + "\n")
    await asyncio.gather(*(one(i) for i in items))
```
❌ `asyncio.gather` over 5,000 calls with no semaphore: the provider returns 429s and the retries make it worse.
✅ A semaphore sized to the rate limit, exponential backoff with jitter, and a checkpoint per item.
💡 The cache key includes the **prompt version**: change the judge prompt and every item is re-judged; rerun the same version and nothing is paid twice.
Caso real: `judgekit`'s runner (asyncio + aiohttp) resumes a 2,000-item run after a laptop sleep without re-calling the judge.

## 5. Gates that trust only validated judges
| Rule | Why |
|---|---|
| A judge can gate only after kappa ≥ 0.6 on the human set | Otherwise the gate measures the judge's noise |
| Re-validate when the judge model, prompt or rubric changes | A new version is a new instrument |
| Gate on the interval of the difference, not the mean ([[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/03 - Evaluation-Driven Pipelines\|paired bootstrap]]) | Small eval sets are noisy |
| Store verdict **and reason** per item | Disagreements are debugged from the reasons |
| Sample production traffic for a monthly human spot check | Catches judge drift as traffic changes |

Caso real: P2's CI fails a PR when the validated panel shows a regression whose interval is below the margin; the report lists the reasons of the items that flipped.

---

## 🧠 Cheat Sheet
| Question | Answer |
|---|---|
| Agreement metric | Cohen's kappa (weighted for 1-5 scales; Krippendorff for many raters) |
| Bar to gate | kappa ≥ 0.6 on 60+ stratified human labels, with its interval |
| Panel | 3 judges from different families, majority vote, escalate splits |
| Concurrency | `asyncio.Semaphore(limit)` sized to the rate limit |
| Retries | Exponential backoff + jitter on rate limits only |
| Resume | JSONL checkpoint keyed by item + judge + prompt version |
| Gate | Only validated judges; interval of the difference |
| Re-validate | On any change of judge model, prompt or rubric |

## 🎤 Interview Angle
- **Trade-off:** validation costs human labels up front, but without it every metric downstream is unfalsifiable; a panel triples calls but cuts bias and lets small, cheap judges do most of the work.
- **30-second answer:** "I treat the judge as an instrument: I validate it against 60 stratified human labels with Cohen's kappa and only let judges with kappa of at least 0.6 gate a release. I use a panel of small judges from different families with escalation of split votes. The runner is async with a semaphore, backoff with jitter and a per-item checkpoint keyed by the prompt version, so runs resume and never pay twice."

## 🔁 Recall
> [!question]- Why can 90% agreement mean a useless judge?
> If 90% of answers are good, a judge that always says "pass" reaches 90% with kappa 0.

> [!question]- What does kappa correct for?
> The agreement two raters would reach by chance given how often each gives each label.

> [!question]- Why judges from different model families in a panel?
> They do not share blind spots, and it reduces self-preference toward the generator's family.

> [!question]- Why put the prompt version in the checkpoint key?
> A new prompt is a new judge, so items must be re-judged; the same version is never paid twice.

> [!question]- When must a judge be re-validated?
> When its model, prompt or rubric changes, and periodically against fresh human spot checks.

## References
- [Verga et al. 2024: Replacing Judges with Juries (PoLL)](https://arxiv.org/abs/2404.18796)
- [Zheng et al. 2023: Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Landis and Koch 1977: The Measurement of Observer Agreement for Categorical Data](https://doi.org/10.2307/2529310)

⬅️ [[06 - Large Language Models/20 - RAG Evaluation Deep Dive/07 - Capstone - Production RAG Eval Harness|07 Capstone]] · 🧭 [[06 - Large Language Models/20 - RAG Evaluation Deep Dive/00 - Welcome to RAG Evaluation Deep Dive|Course]] · 🛠️ P2 M7 and M7b (`judgekit`), P3 M5
