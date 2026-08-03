# Dashboard

A three-window browser view over the pipeline and its experiments. No build step, no
frontend dependencies — FastAPI serves one HTML file, one stylesheet and one script.

```bash
pip install -r dashboard/requirements.txt
python -m dashboard              # http://127.0.0.1:8000
python -m dashboard --port 9000 --reload
```

## What each window does

**1 · Paper** — drop a `.md`/`.mmd` or `.pdf` and see its major-section structure. This runs
Module 2's deterministic splitter (`review_pipeline.modules.sections.extract_sections`), the
same code the real pipeline uses: no LLM call, no API key, no cost. Click a section to read
its raw text.

A PDF is read through its embedded **text layer**, and headings are recognized by shape
(`3 Method`, `4.1 Ablations`, `ABSTRACT`, `Appendix A …`) so the splitter has something to
split on. That is a convenience, not the pipeline's PDF path — a scanned PDF has no text
layer and is reported as such rather than mis-parsed. For the real conversion run
`python -m review_pipeline.main --pdf paper.pdf` (needs a GPU) and upload the markdown.

**2 · Prior work** — the PDFs in `prior_work/`, each showing the four registry slots and
what fills them, straight from `experiments/registry.py`. Uploading a PDF drops it into
`prior_work/` (it never overwrites an existing file) and flags it as unregistered until you
declare its slots in the registry. Registry inconsistencies (`registry.check()`) and
declared-but-missing PDFs are surfaced here too. Clicking a filled slot jumps to its tab.

Windows 1 and 2 are the input rail, and it **collapses** — the chevron on the leading edge of
window 3, or `⌘\` / `Ctrl+\`, gives the results the full width. The chevron points the way
the rail will go. The state is part of the URL, so a collapsed rail survives a reload.

**3 · Baselines & ablations** — tabs over `experiments/results/`:

| tab group | tabs |
| --- | --- |
| overview | **Comparison** — the cross-experiment matrix and the comparison report; **All arms** — the slot matrix and every arm's availability |
| produce reviews | v0 baseline, plus one tab per built use-case-1 package (external baselines, hybrid-stage ablations) |
| measure reviews | one tab per built use-case-2 package (review metrics, score checks) |
| not in the registry | anything that wrote results without being declared |

### Reading an experiment

A tab opens on its run's report as a **landing page**: the report's own headline bullets and
callouts as cards, then its `##` sections, with the methodology sections (*how to read this*,
*notation*, *provenance*, *caveats*) collapsed and the findings open. Nothing is summarized
by the dashboard — the highlights are lifted verbatim from the report, because a dashboard
that writes its own summary of a report can contradict it.

From there you **expand into the evidence**. Where a package wrote per-paper documents they
appear as a row of paper ids under the report:

| package | landing | expands into |
| --- | --- | --- |
| `p01_e1_issue_coverage` | `consensus/consensus.md` — concerns ranked by how many sources raised them | `consensus/papers/<id>.md`, `sidebyside/<id>.md` |
| `p01_e2_novelty_gate` | `gate-22/report.md` — the novelty gate's verdicts | `matrix/<id>.md`, the per-paper novelty matrix |

Links *inside* a report follow through to the same reader rather than 404ing (the gate
report's `[14](../matrix/14.md)` opens paper 14's matrix), and relative chart images resolve
against the run directory.

### The cross-experiment matrix

The Comparison tab's default view puts **every arm-keyed metric every experiment recorded**
in one table — one row per metric, one column per arm, grouped by the package and run it was
read from. The two reference columns come first and are tinted: `v0` is what every
intervention is measured against, and `human_holdout` is what one real reviewer scores
against their colleagues, the ceiling that makes an absolute number interpretable. Each cell
carries its 95% CI, and its paired Δ against v0 where the harness computed one — shown in
accent when the interval excludes 0. Every group names its `run.json` and links to the tab it
came from, so a cell can be traced back to the file that produced it.

Filters: a metric search, CI on/off, Δ on/off, and *only rows that moved* (some arm's paired
interval excludes 0).

### The URL is the view

Tab, run, document, open section, selected arm and review are all in the URL hash, so any
view can be reloaded, bookmarked or pasted to someone else:

```
#tab=p01_e2_novelty_gate&doc=p01_e2_novelty_gate/matrix/14.md
#tab=compare&view=report&sec=paired-differences-against-v0
#tab=p01_e1_issue_coverage&run=align-22&rail=0
```

### Staying current

Packages, runs and documents are discovered from the directory on every request and nothing
is cached server-side, so an experiment run while the page is open needs no code change and
no restart — a package that is not in the registry yet still gets a tab, marked *not in the
registry*. A plain browser reload is all it takes to pick up a new run; the page polls a
fingerprint of `experiments/results/` so an open tab is *told* when the directory changed
underneath it, and the notice reloads on click.

## Boundaries

The dashboard **never runs the pipeline** and never spends an API call. It parses uploads
locally and otherwise reads what is already on disk, so it always reflects the last
experiment run with no copy step in between. Tabs, arms and slots come from
`experiments/registry.py`, so registering a new prior work makes it appear here with no
frontend change.

Assets and documents are served only from under `experiments/results/`, and review files
only from within the requesting arm's own reviews directory.

## Layout

| file | what it holds |
| --- | --- |
| `app.py` | the HTTP layer — uploads, parsing, and thin endpoints over the below |
| `results.py` | everything that understands a *result*: runs, report documents, the matrix |
| `static/index.html` · `styles.css` · `app.js` | the whole frontend, no build step |
