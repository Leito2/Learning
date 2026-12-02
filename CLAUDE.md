# Learning vault: working rules for Claude

This repo is an Obsidian vault (`SW-ML-AI Engineering/`) of compressed AI/ML Engineering courses. The user (Leandro) is a Spanish native with B2-advanced English and learns hungry and fast: the maximum number of up-to-date (2025-2026) concepts, compressed theory, minimalist visuals, example code. Heavy practice lives only in the portfolio repos P0-P4.

**This file is the single source of truth for how notes are written.** `Continuity Prompt.md` keeps the project context (profile, vault structure, technology priorities, pending work) and points here for the format.

- Chat language: Spanish. Note language: English (old Spanish modules 00-04 stay Spanish; do not touch them unless asked). Welcome notes and indexes may mix both.
- The live plan is `PLAN - Cierre de Gaps y Proyectos.md`. Write pending notes in the order of its section 2 and section 5. If the user asks what is pending, read it from the plan; never invent titles.

## 1. Note format: Compact Deep Format
Maximum concept density per line. Each concept uses the most compact carrier that keeps all the information: a sentence, a formula, a table row or a diagram node. No history or filler. **Every fact appears once**: if a diagram or table says it, the prose does not repeat it. Applies to all new notes and to old notes when they are touched. Style references: `10/23/01 - Terraform Fundamentals` and `13/04/04 - GitHub Actions`.

### Skeleton
~~~markdown
# 🏷️ NN - Title (with emoji)

(Hook: 1-2 lines tying the concept to a real AI/ML engineering problem. No "Introduction".)

## 🎯 Objectives
(3-4 bullets with verbs: explain / choose / implement / debug)

```mermaid
(ONE concept map that compresses the whole note and works as its visual index; themed, see section 2)
```

> [!info] Estado 2026
> Current version · what changed in 2025-2026 · what is deprecated or archived · Verified: YYYY-MM

---

## 1. <Concept A>            ← headings name concepts, never template slots
Compressed theory (1-3 sentences, a formula or a table) → annotated example code → ⚠️/💡 right after the code → "Caso real:" in ONE line. Add a picture (section 2) only if a shape explains faster than words.

## N. Landscape 2026         ← only when the topic has alternatives
| Tool | What it is | Use it when |   (one line per tool)

---

## 🧠 Cheat Sheet
(Table or diagram: the ONLY summary of the note.)

## 🎤 Interview Angle
(2-3 bullets: the key trade-off + a 30-second answer)

## 🔁 Recall
> [!question]- Question?
> Answer in 1-2 lines.
(3-5 foldable callouts)

## References
(Max 3 primary sources: official docs, paper, release notes)
⬅️ [[previous note]] · ➡️ [[next note]] · 🧭 [[course 00 note]] · 🛠️ project milestone (e.g. P1 M7c)
~~~

### Line targets
| Note type | Lines |
|---|:-:|
| Course welcome (00) | 40-60: course map + 10-15 term glossary table + which project applies it |
| Core concept note | 150-250 |
| Landscape / comparison note | 120-200 |
| Bridge to Project (last note of a course) | 100-150: course cheat sheet + project milestone + checklist of what to prove in the repo |

### Code rules
- Example code, not labs. One snippet per concept, **≤ 25-30 lines**, runnable in isolation when possible. Every block has a language tag.
- Every meaningful line explains itself: `# WHY:` comments or inline results (`# -> 0.93`).
- **❌/✅ pairs** and **`¡Sorpresa!`** gotchas are the main teaching tools. ⚠️ warnings and 💡 tips go right after the code they refer to, never in a separate "pitfalls" section.
- Every concept has one **"Caso real:"** line that anchors it to a concrete ML or backend scenario.
- No Docker Compose stacks, multi-file setups or long walkthroughs: those belong to the portfolio repos. A 15-25 line "Código de compresión" is optional, only when the snippets do not already show the concept end to end.

### Content rules
- **One concept per note.** A topic with 3+ distinct sub-concepts is split into notes. The last note of a course is a **Bridge to Project**, not a lab.
- **Up to date first:** every note has the `Estado 2026` callout; prefer 2025-2026 tools and flag deprecated ones. Verify version-dependent facts against primary sources before writing.
- When a concept is one member of a group (call types, status codes, balancing modes, percentiles), show the whole group in one table and go deeper on the member the note is about.
- **Wikilinks:** full vault path (`[[10 - Cloud, Infra y Backend/23 - Infrastructure as Code/01 - Terraform Fundamentals - HCL, State and Resource Graph|Terraform]]`) or the exact file name. Never shorthand like `[[09/29 - CI-CD for ML]]`. Inside table rows escape the alias pipe: `[[path\|alias]]`.
- One H1 per note. File names short enough to keep full paths under 260 characters. Never use `:` or `/` in file names.

### Depth by course type
| Course type | Theory | Pictures | LaTeX | Code |
|---|:-:|:-:|:-:|:-:|
| Language / framework (Python, Go, SQL, Docker) | medium | low | low | high (60% code) |
| ML theory and algorithms (DL, CV, NLP, RL) | high | medium-high | high | medium-high |
| Production / infrastructure (serving, MLOps, cloud) | compressed | **high** | medium | high (40/60 theory/examples) |
| Agents / protocols (MCP, LangGraph) | compressed | medium | low | high |
| Transversal / business | low-medium | low | none | none |

Use LaTeX only when one equation replaces a paragraph (latency budgets, metrics, losses).

### Quality check before saving
1. Can a reader explain WHY it works? If not, add foundation.
2. Can a reader spot the WRONG way? If not, add a ❌/✅ pair.
3. Can a reader run ONE snippet and see the concept? If not, add an annotated example.
4. Is it current (2025-2026), and does every fact appear exactly once?

## 2. Visual system: theme, diagrams and pictures
One look for the whole vault and for the `learnenglish` page: **dark, neutral greys and whites, with one subtle crimson accent** used only for what matters (the key node, the focus item, the hop under discussion). Never fill large areas with crimson. ASCII box art is **banned**; decorative logos are banned.

### Palette
| Token | Hex | Use |
|---|---|---|
| background | `#111113` | picture background |
| surface | `#18181b` | node fill |
| text | `#ececee` | labels, strokes |
| muted | `#a1a1aa` | secondary labels, idle or dashed elements |
| line | `#2e2e33` | separators |
| crimson border | `#b3364c` | stroke of key nodes |
| crimson text | `#e5596e` | highlighted label |
| crimson soft | `#2a161b` | fill of key nodes |

Font: IBM Plex Sans (fallback Segoe UI, system-ui); code in IBM Plex Mono.

### Mermaid (the concept map, one per note)
- Max ~12 nodes, few words per node, every edge labeled with what travels (`event`, `request`, `features`). One extra flow or sequence diagram only if it adds information shown nowhere else.
- Start every diagram with this theme line, and mark 1-3 key nodes with the `key` class:
~~~text
%%{init: {'theme': 'base', 'themeVariables': {'background': '#111113', 'primaryColor': '#18181b', 'primaryTextColor': '#ececee', 'primaryBorderColor': '#a1a1aa', 'lineColor': '#a1a1aa', 'secondaryColor': '#18181b', 'tertiaryColor': '#18181b'}}}%%
flowchart LR
    ...
    classDef key fill:#2a161b,stroke:#b3364c,color:#ececee
    class NODE_A,NODE_B key
~~~

### Pictures (SVG files, only when needed)
Use a picture when a shape explains faster than words and Mermaid cannot draw it well: message flows over time, before and after, one versus many, a memory or hardware layout. Most notes need 0-1; production and ML-theory notes may use 2-3.
- **Every course folder has an `assets/` folder.** Every image a note uses lives there: hand-drawn SVGs and any official figure (download it, never hotlink). File name: `NN-short-slug.svg` (note number + topic), for example `02-call-types.svg`.
- Hand-written standalone SVG, no libraries: dark background rect, the palette above, labels 11-13 px, every arrow labeled, unique marker ids, `role="img"` and an `aria-label` that states the claim.
- Embed with the full vault path and a width, then one caption line in italics:
~~~markdown
![[10 - Cloud, Infra y Backend/49 - gRPC for ML Services in Python/assets/02-call-types.svg|680]]
*One arrow is one message. Crimson marks the call type P1 uses for busy callers.*
~~~
- Skeleton of a picture file:
~~~xml
<svg xmlns="http://www.w3.org/2000/svg" width="616" height="236" viewBox="-8 -8 616 236" role="img" aria-label="What the picture proves.">
<style>
  svg { color: #ececee; font-family: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; }
  .node { fill: #18181b; stroke: currentColor; stroke-width: 1.3; }
  .node.key { fill: #2a161b; stroke: #b3364c; }
  .node.dim { stroke: #a1a1aa; stroke-dasharray: 4 3; }
  .edge { fill: none; stroke: currentColor; stroke-width: 1.3; }
  .edge.soft { stroke: #a1a1aa; stroke-dasharray: 3 4; }
  .lbl { font-size: 13px; font-weight: 500; fill: currentColor; }
  .lbl.hot { fill: #e5596e; }
  .sub { font-size: 11.5px; fill: #a1a1aa; }
</style>
<rect x="-8" y="-8" width="616" height="236" fill="#111113"/>
<defs><marker id="arr-slug" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>
<!-- shapes on a grid; text-anchor for alignment; short labels; sentences go in the caption -->
</svg>
~~~
- Before committing a new picture, look at it: open it in the built-in browser (serve the folder with `python -m http.server <port> --bind 127.0.0.1`), take a screenshot, then stop the server.

### Tables
Only as cheat sheets and comparisons, with aligned columns.

## 3. Course workflow: one note per turn
1. Write **one** note in the main thread (no subagents for writing; subagents only for cheap research or bulk independent tasks such as many SVGs). Then validate it:
   `python scripts/check_note.py "path/to/note.md"` checks line count, even code fences, no ASCII art, that every wikilink resolves, that every embedded asset exists, and that Mermaid diagrams use the theme line.
2. In the chat (Spanish), after each note give:
   - a **2-line recap**;
   - an **English Corner** table with 4-6 items: `Expression | Meaning | Example`. Mix phrasal verbs, collocations, formal terms and compound phrases from that note. No repeats within a course. The example sentence is about the note's topic.
   - the name of the next note.
3. When the last note of a course (the Bridge to Project) is done: give a **5-line mini summary** (what the course covers, 3 key ideas, the project milestone that applies it), update the Master Index, Continuity Prompt and Skills Tree, and make **one commit per course**: `feat: add <course> (N notes)`, then push. Stage specific paths, never `git add -A` (it picks up `.obsidian` noise).

## 4. English practice: chat always, artifact as a plus
The English Corner, recaps and vocabulary live **in the chat**, never inside vault notes, and the chat is never replaced. The `/learnenglish` skill (global: `~/.claude/skills/learnenglish/`) adds a live Artifact named `learnenglish` (map, sibling concepts, tiny practice and words per note) with the same visual system as section 2. It is a plus: update it only after the user runs `/learnenglish`. Once the user has run it in a session, keep adding one block to the page after each new note until the topic changes (then rebuild it from the template at the same URL). The same applies when reviewing a course or researching a topic. Exports of that page (PDF and Markdown) go to `C:\Users\Leito\Documents\Learnenglish`, outside this repo.

## 5. Windows notes
Paths over 260 characters need `core.longpaths=true`. Never use `:` or `/` in file names. ASCII backlog: ~145 older notes still have box-drawing diagrams; convert them to themed Mermaid only when a note is touched, never in bulk.
