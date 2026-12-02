# 🧩 01 - KFP v2 Components and Artifacts

A quality loop that only "works on my machine" cannot run in the cloud. KFP v2 makes every step a typed component: it declares what it reads and writes, so the same step runs locally, on Kubeflow or on Vertex AI.

## 🎯 Objectives
- Explain the difference between parameters and artifacts, and when to use each.
- Choose between lightweight, containerized Python and container components.
- Write a component that reads a `Dataset` and writes a `Model` and `Metrics`.
- Wire components into a pipeline with conditions and compile it to YAML.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    I[dsl.importer] -->|Dataset artifact| T[train component]
    P[pipeline params] -->|max_depth, threshold| T
    T -->|Model + Metrics| S[(object storage)]
    T -->|accuracy: float| G[gate component]
    G -->|passed: bool| C{dsl.If}
    C -->|true| R[register model]
    R -->|reads Model uri| S
    PL[@dsl.pipeline] -->|compiler| Y[(pipeline.yaml)]
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class T,Y key
```

> [!info] Estado 2026
> KFP SDK 2.x (2.18 in late 2026). Components use `@dsl.component`, `@dsl.container_component` and `dsl.importer`; control flow uses `dsl.If` / `dsl.Elif` / `dsl.Else`, `dsl.ParallelFor` and `dsl.ExitHandler` (`dsl.Condition` is deprecated). The compiled output is the KFP pipeline spec (IR YAML), the same format Vertex AI Pipelines runs. Verified: 2026-12.

---

## 1. Parameters vs artifacts
Two kinds of data move between steps. **Parameters** are small values that travel inside the pipeline spec. **Artifacts** are files in object storage; steps receive a pointer and a local path.

| | Parameter | Artifact |
|---|---|---|
| Types | `str`, `int`, `float`, `bool`, `list`, `dict` | `Dataset`, `Model`, `Metrics`, `ClassificationMetrics`, `HTML`, `Markdown`, `Artifact` |
| Size | Small (a threshold, a run id) | Any size (a parquet file, a model) |
| Stored in | The run's metadata | Object storage (MinIO, GCS), with `.uri` and `.metadata` |
| Lineage | Recorded as a value | Recorded as a versioned file, linked to the step that made it |
| Declared as | A typed argument or the return value | `Input[Dataset]`, `Output[Model]` |

⚠️ Never pass a dataset as a `str` parameter (for example a JSON dump). It bloats the spec, breaks caching on large inputs and loses lineage.
Caso real: P2 passes `threshold: float` as a parameter and the judged eval set as a `Dataset` artifact.

## 2. The family: kinds of components
| Kind | How you write it | Use it when |
|---|---|---|
| **Lightweight Python** | `@dsl.component(base_image=..., packages_to_install=[...])` | Quick steps in pure Python; the function body is shipped inside the spec |
| Containerized Python | Same decorator + `target_image=...`, then `kfp component build` | The step needs local modules or heavy dependencies baked into an image |
| Container component | `@dsl.container_component` returning `dsl.ContainerSpec` | The step is an existing CLI or a non-Python tool (for example `judgekit eval`) |
| Importer | `dsl.importer(artifact_uri=..., artifact_class=Dataset)` | Bringing an existing file into the pipeline as a typed artifact |

## 3. A lightweight component with artifacts
```python
from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics

@dsl.component(base_image="python:3.11-slim",
               packages_to_install=["pandas==2.2.3", "pyarrow==17.0.0", "scikit-learn==1.5.2"])
def train(data: Input[Dataset], max_depth: int,
          model: Output[Model], metrics: Output[Metrics]) -> float:
    import joblib, pandas as pd                       # WHY: imports go inside; the function runs alone in a container
    from sklearn.tree import DecisionTreeClassifier
    df = pd.read_parquet(data.path)                   # WHY: .path is a local copy of data.uri
    X, y = df.drop(columns="label"), df["label"]
    clf = DecisionTreeClassifier(max_depth=max_depth).fit(X, y)
    joblib.dump(clf, model.path)                      # WHY: write to .path; KFP uploads it to model.uri
    model.metadata["framework"] = "sklearn"           # WHY: searchable metadata, shown in the UI
    acc = float(clf.score(X, y))
    metrics.log_metric("train_accuracy", acc)         # WHY: a Metrics artifact the UI can plot
    return acc                                        # WHY: also a parameter output named "Output"
```
¡Sorpresa! The function cannot use anything defined outside its body: no global helpers, no module-level imports. KFP copies the source of this one function into the container.
💡 `packages_to_install` runs `pip install` on **every** execution. Fine for prototypes; bake an image (`target_image`) once the step is stable.

## 4. Multiple outputs and container components
```python
from typing import NamedTuple
from kfp.dsl import Artifact

@dsl.component(base_image="python:3.11-slim")
def gate(accuracy: float, threshold: float) -> NamedTuple("Out", [("passed", bool), ("reason", str)]):
    from typing import NamedTuple
    Out = NamedTuple("Out", [("passed", bool), ("reason", str)])
    ok = accuracy >= threshold
    return Out(ok, f"accuracy {accuracy:.3f} vs threshold {threshold}")   # -> two named outputs

@dsl.container_component
def judge_eval(dataset: Input[Dataset], report: Output[Artifact]):
    return dsl.ContainerSpec(                        # WHY: any image and CLI becomes a typed step
        image="ghcr.io/your-user/judgekit:0.3.0",
        command=["judgekit", "eval"],
        args=["--data", dataset.path, "--out", report.path],
    )
```
⚠️ A container component's image must write to the exact `report.path` it receives. Writing anywhere else means the artifact is empty and the next step fails.
Caso real: P2 wraps the `judgekit` CLI as a container component instead of rewriting it in Python.

## 5. The pipeline, control flow and compiling
```python
from kfp import compiler

@dsl.pipeline(name="train-and-gate")
def train_and_gate(data_uri: str, max_depth: int = 5, threshold: float = 0.85):
    data = dsl.importer(artifact_uri=data_uri, artifact_class=Dataset, reimport=False)
    t = train(data=data.output, max_depth=max_depth)
    t.set_cpu_limit("2").set_memory_limit("2G")       # WHY: honored by Kubeflow and Vertex
    g = gate(accuracy=t.outputs["Output"], threshold=threshold)
    with dsl.If(g.outputs["passed"] == True):         # WHY: only a model that passes is registered
        register(model=t.outputs["model"])            # (register: another component)

compiler.Compiler().compile(train_and_gate, "train_and_gate.yaml")
```
❌ `t.output` when the step has several outputs: it raises an error.
✅ `t.outputs["model"]` / `t.outputs["Output"]`: name the output you want.
⚠️ `kfp.local` does not run `dsl.If`, `dsl.ParallelFor` or `dsl.ExitHandler` yet; note 02 shows the portable in-component gate.
💡 Passing an output creates the dependency. Use `.after(task)` only when there is an order but no data between the steps.

| Control flow | Does |
|---|---|
| `dsl.If` / `dsl.Elif` / `dsl.Else` | Runs a block only when a parameter condition holds |
| `dsl.ParallelFor(items)` | Fans out one step per item (for example one eval per prompt version) |
| `dsl.Collected` | Gathers the outputs of a `ParallelFor` into a list |
| `dsl.ExitHandler(task)` | Runs a cleanup or notification step even if the pipeline fails |

Caso real: the YAML file is the deliverable. P2 commits `train_and_gate.yaml` and CI checks that it still compiles.

---

## 🧠 Cheat Sheet
| Need | Use |
|---|---|
| Small value between steps | Parameter (typed argument or return) |
| File between steps | `Input[...]` / `Output[...]` artifact, read and write `.path` |
| Quick Python step | `@dsl.component` with imports inside the function |
| Stable step with heavy deps | `target_image` + `kfp component build` |
| Existing CLI or tool | `@dsl.container_component` + `dsl.ContainerSpec` |
| Existing file as input | `dsl.importer` |
| Several outputs | `NamedTuple` return; read with `task.outputs["name"]` |
| Branch on a result | `dsl.If(...)` |
| Portable result | `compiler.Compiler().compile(fn, "x.yaml")` |

## 🎤 Interview Angle
- **Trade-off:** lightweight components are fast to write but install packages on every run; container images are reproducible and fast to start but need a build step.
- **30-second answer:** "In KFP v2 each step is a typed component. Small values go as parameters, files go as artifacts in object storage, so KFP records lineage and can cache steps. I start with lightweight components, move stable steps to images, wrap existing CLIs as container components, and compile the pipeline to one YAML that runs locally or on Vertex."

## 🔁 Recall
> [!question]- What is the difference between `model.path` and `model.uri`?
> `.path` is the local file the step reads or writes; `.uri` is where KFP stores it in object storage.

> [!question]- Why must imports go inside a lightweight component?
> KFP ships only the function's source to the container, so anything outside the body does not exist there.

> [!question]- When do you choose a container component?
> When the step is an existing image or CLI, or not written in Python.

> [!question]- How do you read one of several outputs of a task?
> `task.outputs["name"]`; the return value of a function is named `Output`.

> [!question]- Why not pass a dataset as a string parameter?
> It bloats the spec, hurts caching and loses lineage; use a `Dataset` artifact.

## References
- [KFP docs: Components](https://www.kubeflow.org/docs/components/pipelines/user-guides/components/)
- [KFP docs: Data types (parameters and artifacts)](https://www.kubeflow.org/docs/components/pipelines/user-guides/data-handling/)
- [KFP docs: Control flow](https://www.kubeflow.org/docs/components/pipelines/user-guides/core-functions/control-flow/)

⬅️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/00 - Welcome to ML Pipelines with KFP v2 and Vertex AI|00 Welcome]] · ➡️ [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/02 - Running Pipelines Locally|02 Running Pipelines Locally]] · 🧭 [[09 - MLOps y Produccion/46 - ML Pipelines with KFP v2 and Vertex AI/00 - Welcome to ML Pipelines with KFP v2 and Vertex AI|Course]] · 🛠️ P2 M7b
