"""The target paper's own experimental setting — task, data, metrics, baselines.

This exists because of what the comparability gate actually requires:

    A paper is treated as directly comparable only if it matches the same task definition,
    the same dataset/benchmark, and the same primary evaluation metric.

That is a comparison between two settings, and our first implementation only ever had one of
them — whatever setting the *claim* happened to mention. Asking a judge "is this candidate in
a matched setting?" without telling it what setting to match against is asking for a vibe.

The extracted setting does two jobs:

1. **Seeds the pool.** The baselines a paper runs against are its strongest novelty evidence:
   the authors themselves chose them as the closest comparable work, and their numbers appear
   in the same table. :mod:`.evidence` matches these names against the References section and
   promotes the resolved works to the front of the candidate pool.
2. **Grounds the gate.** The judge is given the target's task, datasets and primary metric
   explicitly, so `dataset_match` is a lookup rather than a guess.

One LLM call per paper, arm-independent, cached alongside the claims.
"""
from __future__ import annotations

import re

from experiments.common.corpus import PaperRecord
from experiments.common.llm import call_tool_json
from experiments.p01_e2_novelty_gate.schemas import SETTING_TOOL

PROMPT_VERSION = "setting_v1"

#: Sections worth reading for an experimental setting. Everything the paper says about what
#: it ran and what it compared against lives here; the introduction and related work do not
#: pin down a benchmark.
_WANTED = ("experiment", "evaluation", "setup", "result", "benchmark", "dataset",
           "implementation", "empirical", "study", "analysis", "comparison", "main")

#: Cap on the experiments text sent. Generous — tables of numbers are token-heavy and the
#: baseline names live inside them.
CONTEXT_CHARS = 20_000

SYSTEM = """\
You are recording what a paper evaluates itself on, so that another paper can be checked for
comparability against it.

You are reading for facts, not judging quality. Three things matter and they are the criteria
someone else will apply:

1. The **task**: what goes in, what comes out, under what conditions.
2. The **datasets or benchmarks** results are reported on, by their published names.
3. The **primary metric** the paper's headline claim rests on. Pick one. If several are
   reported, choose the one the abstract or the main table leads with.

Then list the **baselines**: prior systems whose numbers appear next to the paper's own in a
comparison. Mark a row `compared_against` only when the paper actually reports its numbers.
An ablation of the paper's own method is `ablation_of_ours`; a system mentioned in passing is
`cited_for_context`. Copy the inline citation where the paper gives one — that is what lets
us find the work.

If the paper reports no experiments, return an empty dataset and baseline list and say so in
the task field. Do not invent a benchmark."""

USER_TEMPLATE = """\
Paper: {title}

{text}

Record this paper's experimental setting with the submit_experimental_setting tool."""


def experiments_context(paper: PaperRecord) -> str:
    """The paper's experimental sections, or the tail of the body if they cannot be found."""
    try:
        from paperlib.sections import extract_sections
        sections = (extract_sections(paper.markdown()) or {}).get("sections", [])
    except Exception:
        sections = []

    picked = []
    for section in sections:
        title = (section.get("title") or "").lower()
        if any(k in title for k in _WANTED) and not any(
                k in title for k in ("related", "reference", "bibliograph")):
            picked.append(f"## {section.get('title')}\n{section.get('raw') or ''}")

    text = "\n\n".join(picked)
    if len(text) < 500:
        # No recognizable experiments section — fall back to the tail of the body, which is
        # where results normally sit, rather than silently sending an empty prompt.
        body = paper.body_text() or paper.markdown() or ""
        text = body[-CONTEXT_CHARS:]
    return text[:CONTEXT_CHARS]


def normalize(raw: dict) -> dict:
    """A raw model answer → the stored setting record.

    Separate from :func:`extract_setting` because the answer does not always arrive from a
    tool call. The DeepReviewer notebook (``bundle.py`` → ``notebook/runner.py`` → ``ingest``)
    asks an open-weight model for the same object as plain JSON, and its record has to be the
    same shape as the API judge's or the two are not comparable.
    """
    baselines = [b for b in (raw.get("baselines") or []) if isinstance(b, dict) and b.get("name")]
    return {
        "task": (raw.get("task") or "").strip(),
        "datasets": [d for d in (raw.get("datasets") or []) if isinstance(d, str) and d.strip()],
        "primary_metric": (raw.get("primary_metric") or "").strip(),
        "other_metrics": [m for m in (raw.get("other_metrics") or []) if isinstance(m, str)],
        "baselines": baselines,
        "compared_against": [b["name"] for b in baselines
                             if b.get("role") == "compared_against"],
        "evidence_quote": (raw.get("evidence_quote") or "").strip(),
        "prompt_version": PROMPT_VERSION,
    }


def extract_setting(paper: PaperRecord, vendor, *, max_tokens: int = 4500) -> dict:
    """One call → ``{task, datasets, primary_metric, baselines, ...}``.

    The budget is sized for a paper with a long comparison table: one corpus paper
    truncated at 2500 tokens mid-baseline-list, and a truncated setting fails the
    whole gate for that paper rather than degrading it.
    """
    return normalize(call_tool_json(
        vendor, SETTING_TOOL, SYSTEM,
        USER_TEMPLATE.format(title=paper.title or f"paper {paper.stem}",
                             text=experiments_context(paper)),
        max_tokens=max_tokens, label=f"setting[{paper.stem}]",
    ))


def format_setting(setting: dict) -> str:
    """The target's setting as the adjudicator sees it — the left side of the gate."""
    if not setting:
        return "(the target paper's experimental setting could not be extracted)"
    datasets = ", ".join(setting.get("datasets") or []) or "(none reported)"
    compared = ", ".join(setting.get("compared_against") or []) or "(none identified)"
    return (f"TASK: {setting.get('task') or '(unstated)'}\n"
            f"DATASETS / BENCHMARKS: {datasets}\n"
            f"PRIMARY METRIC: {setting.get('primary_metric') or '(unstated)'}\n"
            f"BASELINES THE PAPER RUNS AGAINST: {compared}")


_CITATION_YEAR = re.compile(r"(19|20)\d{2}")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+-]{2,}")


def baseline_keys(setting: dict) -> list[str]:
    """Lowercased tokens that identify a baseline, for matching against reference entries.

    Both the system name (``MovieDreamer``) and any author-year in the inline citation are
    usable handles: a References entry will carry one or the other.
    """
    keys: list[str] = []
    for entry in setting.get("baselines") or []:
        if entry.get("role") != "compared_against":
            continue
        name = (entry.get("name") or "").strip()
        if name:
            keys.append(name.lower())
        citation = entry.get("citation") or ""
        surnames = [w.lower() for w in _WORD.findall(citation)
                    if w.lower() not in ("et", "al", "and")]
        year = _CITATION_YEAR.search(citation)
        if surnames and year:
            keys.append(f"{surnames[0]} {year.group()}")
    return list(dict.fromkeys(k for k in keys if len(k) > 2))
