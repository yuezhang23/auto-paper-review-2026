"""Reading ``experiments/results/`` — runs, documents, and the cross-experiment matrix.

The dashboard's HTTP layer (:mod:`dashboard.app`) stays thin because everything that has to
understand what a *result* looks like lives here. Three jobs:

* **runs** — find the run directories a package wrote and read their envelopes. A package is
  discovered from disk rather than from a hard-coded list, so an experiment run after this
  file was written still appears.
* **documents** — the markdown reports. A report is not served as one wall of HTML: it is
  split into its ``##`` sections, the methodology sections are marked to start collapsed, and
  the headline bullets and blockquote callouts are lifted out as *highlights*. That is what
  lets a tab open on the insight and expand into the evidence behind it.
* **the matrix** — every arm-keyed metric any experiment recorded, put in one table with one
  column per arm, so v0 and the human ceiling can be read next to each arm in parallel.

Nothing here writes, and nothing here runs the pipeline.
"""
from __future__ import annotations

import json
import posixpath
import re
from pathlib import Path
from typing import Any, Iterable

import markdown as markdown_lib

from experiments import registry
from experiments.common import RESULTS_ROOT

#: Run envelopes are written under one of these names depending on the harness.
RUN_JSON_NAMES = ("run.json", "run_arm.json")
#: The landing report a run writes. First match wins.
REPORT_NAMES = ("report.md", "comparison.md", "consensus.md", "README.md")

#: Directories whose markdown is a *review*, not an analysis — the review browser owns those.
_NOT_DOCS = {"reviews", "raw"}


# ── markdown → HTML, with links that stay inside the dashboard ─────────────────────

_LINK = re.compile(r'(?P<attr>href|src)="(?P<url>[^"]+)"')


def _resolve(url: str, base: str) -> str:
    """A relative link inside a report, resolved to a path under ``experiments/results/``."""
    return posixpath.normpath(posixpath.join(base, url)).lstrip("/")


def render_markdown(text: str, base: str | None = None) -> str:
    """Render one markdown chunk.

    ``base`` is the document's directory relative to ``experiments/results/``. With it, the
    two kinds of relative link the reports actually use are rewritten: a sibling ``.md``
    becomes an in-dashboard route (``#doc=…``) so the reader can follow it without leaving
    the page, and a relative image becomes an ``/api/asset`` URL — without which every chart
    embedded in ``comparison.md`` renders broken.
    """
    html = markdown_lib.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    if base is None:
        return html

    def fix(m: re.Match[str]) -> str:
        attr, url = m.group("attr"), m.group("url")
        if url.startswith(("http://", "https://", "#", "mailto:", "/api/")):
            return m.group(0)
        target = _resolve(url.split("#")[0], base)
        if attr == "href" and target.endswith(".md"):
            return f'href="#doc={target}"'
        if attr == "src":
            return f'src="/api/asset?path={target}"'
        if attr == "href":
            return f'href="/api/asset?path={target}" target="_blank" rel="noopener"'
        return m.group(0)

    return _LINK.sub(fix, html)


# ── documents: a report split into a landing page and its evidence ─────────────────

#: Sections that explain the method rather than report a result. They stay in the document —
#: a report whose caveats are hidden is a worse report — but they start collapsed.
_QUIET_SECTION = re.compile(
    r"how to read|notation|provenance|this run|caveat|where the detail|how to regenerate|"
    r"glossary|what this measures|reading the|appendix",
    re.IGNORECASE,
)
#: Sections whose bullets are the report's own summary of itself.
_HEADLINE_SECTION = re.compile(
    r"headline|what .* found|key finding|takeaway|top.?line|verdict|summary|in one",
    re.IGNORECASE,
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _split_sections(text: str) -> tuple[str | None, list[str], list[dict]]:
    """``(title, lede lines, sections)`` — the document cut at its ``##`` headings.

    Cutting the *markdown* rather than the rendered HTML keeps every table and fenced block
    intact; each chunk is rendered on its own afterwards.
    """
    title: str | None = None
    lede: list[str] = []
    sections: list[dict] = []
    current: dict | None = None
    fenced = False

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced:
            heading = re.match(r"^(#{1,2})\s+(.+?)\s*$", line)
            if heading and len(heading.group(1)) == 1 and title is None and current is None:
                title = heading.group(2)
                continue
            if heading and len(heading.group(1)) == 2:
                current = {"title": heading.group(2), "lines": []}
                sections.append(current)
                continue
        (current["lines"] if current else lede).append(line)
    return title, lede, sections


def _top_level_bullets(lines: Iterable[str]) -> list[str]:
    """The ``- `` items at column zero, each with its indented continuation lines."""
    bullets: list[str] = []
    for line in lines:
        if re.match(r"^[-*]\s+\S", line):
            bullets.append(line[2:].strip())
        elif bullets and line.startswith(("  ", "\t")) and line.strip():
            bullets[-1] += " " + line.strip()
        elif line.strip() and not line.startswith(("|", ">")):
            # Prose after the list ends it; a table or quote does not belong to it either.
            if bullets:
                break
    return bullets


def _blockquotes(lines: Iterable[str]) -> list[str]:
    """Blockquote paragraphs, joined — the reports use one for a verdict that overrides a table."""
    quotes: list[str] = []
    buf: list[str] = []
    for line in lines:
        if line.startswith(">"):
            body = line[1:].strip()
            if body:
                buf.append(body)
            elif buf:
                buf.append("")
        elif buf:
            quotes.append("\n".join(buf).strip())
            buf = []
    if buf:
        quotes.append("\n".join(buf).strip())
    return [q for q in quotes if q]


def _highlights(lede: list[str], sections: list[dict], base: str) -> list[dict]:
    """What the document says about itself, before anyone expands anything.

    Taken from the report's own headline section and its blockquote callouts rather than
    re-derived here — a dashboard that computes its own summary of a report can disagree with
    the report, and then neither can be trusted.
    """
    out: list[dict] = []
    for section in sections:
        if not _HEADLINE_SECTION.search(section["title"]):
            continue
        for bullet in _top_level_bullets(section["lines"])[:8]:
            out.append(
                {"kind": "point", "html": _inline(bullet, base), "section": _slug(section["title"])}
            )
        break

    for section in sections:
        for quote in _blockquotes(section["lines"]):
            out.append(
                {"kind": "callout", "html": render_markdown(quote, base),
                 "section": _slug(section["title"])}
            )
    for quote in _blockquotes(lede):
        out.insert(0, {"kind": "callout", "html": render_markdown(quote, base), "section": None})

    if not out:
        prose = [ln for ln in lede if ln.strip() and not ln.startswith("<!--")]
        if prose:
            out.append({"kind": "point", "html": _inline(" ".join(prose[:3]), base), "section": None})
    return out[:10]


def _inline(text: str, base: str) -> str:
    """Render a fragment without wrapping it in its own paragraph."""
    html = render_markdown(text, base).strip()
    if html.startswith("<p>") and html.endswith("</p>"):
        html = html[3:-4]
    return html


def read_doc(rel_path: str) -> dict:
    """One markdown document, as a landing page plus expandable sections."""
    target = (RESULTS_ROOT / rel_path).resolve()
    if not target.is_relative_to(RESULTS_ROOT.resolve()) or not target.is_file():
        raise FileNotFoundError(rel_path)

    text = target.read_text(errors="replace")
    base = posixpath.dirname(rel_path)
    title, lede, raw_sections = _split_sections(text)

    sections = [
        {
            "id": _slug(s["title"]),
            "title": s["title"],
            "html": render_markdown("\n".join(s["lines"]).strip(), base),
            "quiet": bool(_QUIET_SECTION.search(s["title"])),
            "chars": sum(len(ln) for ln in s["lines"]),
        }
        for s in raw_sections
    ]
    lede_text = "\n".join(ln for ln in lede if not ln.strip().startswith("<!--")).strip()

    return {
        "path": rel_path,
        "title": title or target.stem,
        "lede_html": render_markdown(lede_text, base) if lede_text else "",
        "highlights": _highlights(lede, raw_sections, base),
        "sections": sections,
        "generated_by": _generator(text),
        "mtime": round(target.stat().st_mtime),
    }


def _generator(text: str) -> str | None:
    m = re.search(r"<!--\s*generated by\s+(.+?)\s*(?:·|-->)", text)
    return m.group(1) if m else None


# ── runs ──────────────────────────────────────────────────────────────────────────

def run_json(run_dir: Path) -> Path | None:
    return next((run_dir / n for n in RUN_JSON_NAMES if (run_dir / n).is_file()), None)


def _report(run_dir: Path) -> Path | None:
    return next((run_dir / n for n in REPORT_NAMES if (run_dir / n).is_file()), None)


def run_dirs(package_dir: Path) -> list[Path]:
    """Run directories, richest first.

    A run is any child directory carrying a run envelope, a report, or a ``reviews/`` tree —
    the three shapes the harnesses actually write. Keying only on ``run.json`` would silently
    drop the arms that write ``run_arm.json``.
    """
    if not package_dir.is_dir():
        return []
    runs = [
        d for d in package_dir.iterdir()
        if d.is_dir() and (run_json(d) or _report(d) or (d / "reviews").is_dir())
    ]
    return sorted(runs, key=lambda d: (len(list(d.rglob("*"))), d.name), reverse=True)


def packages() -> list[str]:
    """Every package directory on disk that holds something to show."""
    if not RESULTS_ROOT.is_dir():
        return []
    return sorted(
        d.name for d in RESULTS_ROOT.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (run_dirs(d) or any(d.glob("*.md")))
    )


def load_run(run_dir: Path) -> dict:
    """A run's envelope, the path to its report, and its charts.

    The report is returned as a *path*, not as HTML: the frontend fetches it through
    :func:`read_doc` so every report — whichever tab it sits under — gets the same landing
    page treatment.
    """
    payload: dict = {}
    envelope = run_json(run_dir)
    if envelope:
        try:
            payload = json.loads(envelope.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            return {"run_id": run_dir.name, "error": f"unreadable {envelope.name}: {exc}"}

    config = payload.get("config", {})
    report = _report(run_dir)
    rel = str(run_dir.relative_to(RESULTS_ROOT))

    return {
        "run_id": config.get("run_id", run_dir.name),
        "dir": rel,
        "arm": config.get("arm"),
        "vendor": _run_vendor(config),
        "timestamp": config.get("timestamp") or config.get("finished_at"),
        "git_sha": config.get("git_sha"),
        "git_dirty": config.get("git_dirty"),
        "n_papers": (config.get("corpus") or {}).get("n"),
        "corpus": (config.get("corpus") or {}).get("name"),
        "vendors": config.get("vendors"),
        "report": f"{rel}/{report.name}" if report else None,
        "envelope": f"{rel}/{envelope.name}" if envelope else None,
        "charts": [
            {"name": c.stem.replace("_", " "), "path": str(c.relative_to(RESULTS_ROOT))}
            for c in sorted(run_dir.rglob("*.png"))
        ],
        "summary": payload.get("summary"),
    }


# ── the same arm on different vendors ─────────────────────────────────────────────

#: What a run records when it predates ``--vendor``. Those runs were all DeepSeek.
BASE_VENDOR = "deepseek"


def _run_vendor(config: dict) -> str:
    """Which LLM vendor produced a run, from its ``arm.describe()`` params."""
    params = ((config.get("params") or {}).get("params")) or {}
    return params.get("vendor") or BASE_VENDOR


def _review_facts(path: Path) -> dict:
    """Rating, confidence and size for one review file.

    Parsed with the experiments layer's own parser rather than a second regex here, so the
    dashboard cannot disagree with the metrics about what a review says. A file that does not
    parse is reported as unparsed rather than as a zero — a truncated review and a review
    that scored 0 are different findings.
    """
    from experiments.common.review_md import parse_review_markdown

    text = path.read_text(errors="replace")
    parsed = parse_review_markdown(text)
    facts = {
        "path": str(path.relative_to(RESULTS_ROOT)),
        "chars": len(text),
        "words": len(text.split()),
        "parsed": parsed is not None,
    }
    if parsed:
        facts |= {
            "rating": parsed.get("rating") or None,
            "confidence": parsed.get("confidence") or None,
            "n_strengths": len(parsed.get("strengths") or []),
            "n_weaknesses": len(parsed.get("weaknesses") or []),
            "n_questions": len(parsed.get("questions") or []),
        }
    return facts


def vendor_index(package: str) -> dict:
    """Every vendor this package's arm has been run on, joined paper by paper.

    One column per vendor, one row per paper — the shape the question "does the model change
    the review?" actually has. Runs are matched on paper stem, so a vendor that covers fewer
    papers leaves gaps rather than shifting the rows out of line.
    """
    runs = []
    for run_dir in run_dirs(RESULTS_ROOT / package):
        reviews = run_dir / "reviews"
        if not reviews.is_dir():
            continue
        run = load_run(run_dir)
        files = sorted((p for p in reviews.glob("*.md")), key=lambda p: _stem_key(p.stem))
        if not files:
            continue
        runs.append({"run": run, "reviews": {p.stem: p for p in files}})

    if not runs:
        return {"package": package, "vendors": [], "papers": [], "base": BASE_VENDOR}

    # One run per vendor — the richest, since a smoke run and a full run can both be on disk.
    by_vendor: dict[str, dict] = {}
    for entry in runs:
        vendor = entry["run"]["vendor"]
        if len(entry["reviews"]) > len(by_vendor.get(vendor, {}).get("reviews", {})):
            by_vendor[vendor] = entry

    stems = sorted({s for e in by_vendor.values() for s in e["reviews"]}, key=_stem_key)
    facts: dict[str, dict[str, dict]] = {
        vendor: {stem: _review_facts(path) for stem, path in entry["reviews"].items()}
        for vendor, entry in by_vendor.items()
    }

    vendors = []
    for vendor, entry in sorted(by_vendor.items(), key=lambda kv: kv[0] != BASE_VENDOR):
        rows = list(facts[vendor].values())
        rated = [r["rating"] for r in rows if r.get("rating")]
        vendors.append(
            {
                "vendor": vendor,
                "run_id": entry["run"]["run_id"],
                "dir": entry["run"]["dir"],
                "model": (entry["run"].get("vendors") or {}).get("review")
                         or (entry["run"].get("vendors") or {}).get("default"),
                "n": len(rows),
                "n_unparsed": sum(1 for r in rows if not r["parsed"]),
                "mean_rating": round(sum(rated) / len(rated), 2) if rated else None,
                "mean_words": round(sum(r["words"] for r in rows) / len(rows)) if rows else None,
            }
        )

    papers = [
        {"stem": stem, "cells": {v: facts[v][stem] for v in facts if stem in facts[v]}}
        for stem in stems
    ]
    return {"package": package, "base": BASE_VENDOR, "vendors": vendors, "papers": papers}


# ── the document index for one package ────────────────────────────────────────────

def doc_index(package: str) -> dict:
    """The markdown a package wrote, split into landing reports and drill-down collections.

    A *collection* is a directory of per-paper documents (``papers/``, ``matrix/``,
    ``sidebyside/``): the evidence a landing report's rows are made of. Keeping them out of
    the tab's main flow and behind a paper picker is what makes the landing page a landing
    page rather than a table of contents for 22 files.
    """
    package_dir = RESULTS_ROOT / package
    if not package_dir.is_dir():
        return {"package": package, "landings": [], "collections": []}

    by_dir: dict[Path, list[Path]] = {}
    for md in package_dir.rglob("*.md"):
        if any(part in _NOT_DOCS for part in md.relative_to(package_dir).parts):
            continue
        by_dir.setdefault(md.parent, []).append(md)

    landings: list[dict] = []
    collections: list[dict] = []
    for directory, files in sorted(by_dir.items()):
        rel_dir = directory.relative_to(package_dir)
        # A README inside a per-paper directory explains the directory; it is not one of the
        # papers, so it belongs with the landing reports rather than in the paper picker.
        readmes = [f for f in files if f.name.lower() == "readme.md"]
        files = sorted((f for f in files if f not in readmes), key=lambda p: _stem_key(p.stem))
        for readme in readmes:
            landings.append(
                {
                    "path": str(readme.relative_to(RESULTS_ROOT)),
                    "name": readme.name,
                    "dir": str(rel_dir) if str(rel_dir) != "." else "",
                    "label": _doc_label(readme, rel_dir),
                }
            )
        if len(files) >= 3 and directory != package_dir:
            collections.append(
                {
                    "name": str(rel_dir),
                    "label": _collection_label(rel_dir.name),
                    "docs": [
                        {"path": str(f.relative_to(RESULTS_ROOT)), "stem": f.stem}
                        for f in files
                    ],
                }
            )
            continue
        for f in files:
            landings.append(
                {
                    "path": str(f.relative_to(RESULTS_ROOT)),
                    "name": f.name,
                    "dir": str(rel_dir) if str(rel_dir) != "." else "",
                    "label": _doc_label(f, rel_dir),
                }
            )
    return {"package": package, "landings": landings, "collections": collections}


_COLLECTION_LABELS = {
    "papers": "per paper — the concerns behind one paper's row",
    "matrix": "per paper — the novelty matrix behind one paper's row",
    "sidebyside": "per paper — every arm against the canonical issue list",
    "parsed": "per arm — the parsed reviews",
}


def _collection_label(name: str) -> str:
    return _COLLECTION_LABELS.get(name, f"per paper — {name}")


def _doc_label(path: Path, rel_dir: Path) -> str:
    stem = path.stem
    where = "" if str(rel_dir) == "." else f"{rel_dir}/"
    return f"{where}{stem}".replace("_", " ")


def _stem_key(stem: str) -> tuple[int, str]:
    """Paper ids are numeric strings — sort them as numbers, not as text."""
    return (int(stem), "") if stem.isdigit() else (10**9, stem)


# ── the cross-experiment matrix ───────────────────────────────────────────────────

#: Bookkeeping fields on a metric block — not metrics.
_NOT_A_METRIC = {
    "n", "n_papers", "arm", "arm_id", "label", "origin", "slot", "use_case", "method",
    "underpowered", "p", "ci_low", "ci_high", "value", "n_with_dimensions", "n_issues",
    "n_major", "n_minor", "n_unassessable",
}


def _is_estimate(value: Any) -> bool:
    return isinstance(value, dict) and {"value", "ci_low", "ci_high"} <= value.keys()


def _cell(est: dict) -> dict:
    return {
        "value": est.get("value"),
        "ci_low": est.get("ci_low"),
        "ci_high": est.get("ci_high"),
        "n": est.get("n"),
        "p": est.get("p"),
        "underpowered": est.get("underpowered"),
        "method": est.get("method"),
    }


def _metric_cells(block: dict) -> dict[str, dict]:
    """A per-arm block flattened to ``metric name → cell``, one level of nesting deep.

    The harnesses nest a little (``rating_agreement.pearson``, ``by_category.novelty``), and
    that nesting carries the meaning, so it is kept in the name rather than flattened away.
    """
    out: dict[str, dict] = {}
    for key, value in block.items():
        if key in _NOT_A_METRIC:
            continue
        if _is_estimate(value):
            out[key] = _cell(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = {"value": value}
        elif isinstance(value, dict):
            for sub, sub_value in value.items():
                if sub in _NOT_A_METRIC:
                    continue
                if _is_estimate(sub_value):
                    out[f"{key} · {sub}"] = _cell(sub_value)
                elif isinstance(sub_value, (int, float)) and not isinstance(sub_value, bool):
                    out[f"{key} · {sub}"] = {"value": sub_value}
    return out


_VS = re.compile(r"^(?P<arm>.+?)_vs_(?P<base>.+)$")


def _paired_cells(block: dict, arm_ids: set[str]) -> dict[str, dict]:
    """``arm → {base, cells}`` from a ``paired`` block, whichever key shape it uses."""
    out: dict[str, dict] = {}
    for key, metrics in block.items():
        if not isinstance(metrics, dict):
            continue
        match = _VS.match(key)
        arm, base = (match.group("arm"), match.group("base")) if match else (key, BASE_ARM)
        if arm not in arm_ids:
            continue
        cells = {re.sub(r"^delta_", "", name): cell for name, cell in _metric_cells(metrics).items()}
        out[arm] = {"base": base, "cells": cells}
    return out


def _arm_keyed(block: Any, arm_ids: set[str]) -> bool:
    return (
        isinstance(block, dict)
        and bool(arm_ids & block.keys())
        and all(isinstance(v, dict) for v in block.values() if v is not None)
    )


def _matrix_group(package: str, run: dict, arm_ids: set[str]) -> list[dict]:
    """Every arm-keyed metric block in one run, as matrix groups."""
    summary = run.get("summary")
    if not isinstance(summary, dict):
        return []

    paired: dict[str, dict] = {}
    for name, block in summary.items():
        if "paired" in name and isinstance(block, dict):
            paired.update(_paired_cells(block, arm_ids))

    groups: list[dict] = []
    for name, block in summary.items():
        if "paired" in name or not _arm_keyed(block, arm_ids):
            continue
        per_arm = {
            arm: _metric_cells(metrics)
            for arm, metrics in block.items()
            if arm in arm_ids and isinstance(metrics, dict)
        }
        metric_names: list[str] = []
        for arm in sorted(per_arm, key=lambda a: a != BASE_ARM):
            for metric in per_arm[arm]:
                if metric not in metric_names:
                    metric_names.append(metric)
        if not metric_names:
            continue

        rows = [
            {
                "metric": metric,
                "cells": {arm: cells[metric] for arm, cells in per_arm.items() if metric in cells},
                "deltas": {
                    arm: {"base": d["base"], **d["cells"][metric]}
                    for arm, d in paired.items() if metric in d["cells"]
                },
                "delta_only": False,
            }
            for metric in metric_names
        ]
        # A paired delta whose name does not match any absolute metric still belongs in the
        # table — as its own row, rather than attached to a metric it may not be about.
        for metric in _unmatched(paired, metric_names):
            rows.append(
                {
                    "metric": metric,
                    "cells": {},
                    "deltas": {
                        arm: {"base": d["base"], **d["cells"][metric]}
                        for arm, d in paired.items() if metric in d["cells"]
                    },
                    "delta_only": True,
                }
            )
        groups.append(
            {
                "package": package,
                "run_id": run["run_id"],
                "dir": run["dir"],
                "report": run.get("report"),
                "block": name,
                "n_papers": run.get("n_papers"),
                "rows": rows,
            }
        )
        paired = {}  # deltas belong to the first arm-keyed block only
    return groups


def _unmatched(paired: dict[str, dict], known: list[str]) -> list[str]:
    names: list[str] = []
    for d in paired.values():
        for metric in d["cells"]:
            if metric not in known and metric not in names:
                names.append(metric)
    return names


#: The arm every paired comparison is taken against — the shipped default scoring
#: configuration. Named here rather than in the registry because it is a fact about how the
#: *table* is read, not about which arms exist.
BASE_ARM = "sc_grounded"

#: Arm-keyed rows that are not scoring arms. The novelty gate reports the real reviewers'
#: aligned dimension scores under this key, and it is the control the whole table leans on, so
#: dropping it for not being in the registry would remove the only row with ground truth in it.
_EXTRA_ARMS = {
    "human_committee": "Human committee (real reviewers, aligned)",
}

#: Groups shown before the rest.
_GROUP_ORDER = ()


def compare_matrix() -> dict:
    """Every arm-keyed metric any experiment recorded, in one table.

    One column per arm, the base arm first: `sc_grounded` is the shipped configuration every
    other one is measured against. Every group names the package, run and block it was read
    from, so any cell can be traced back to the file that produced it.
    """
    try:
        arms = list(registry.scoring_arms())
    except ImportError:
        arms = []
    arm_ids = {a.arm_id for a in arms} | set(_EXTRA_ARMS)

    groups: list[dict] = []
    for package in packages():
        for run_dir in run_dirs(RESULTS_ROOT / package):
            run = load_run(run_dir)
            if "error" not in run:
                groups.extend(_matrix_group(package, run, arm_ids))

    groups.sort(key=lambda g: (g["package"] not in _GROUP_ORDER, g["package"], g["run_id"]))

    used = {arm for g in groups for row in g["rows"]
            for arm in list(row["cells"]) + list(row["deltas"])}
    columns = [
        {
            "arm_id": a.arm_id,
            "label": a.label,
            "origin": "scoring",
            "is_reference": a.arm_id == BASE_ARM,
            "available": True,
        }
        for a in arms
        if a.arm_id in used or a.arm_id == BASE_ARM
    ]
    columns += [
        {"arm_id": i, "label": label, "origin": "control",
         "is_reference": True, "available": True}
        for i, label in _EXTRA_ARMS.items() if i in used
    ]
    return {"columns": columns, "groups": groups, "base_arm": BASE_ARM}


# ── freshness ─────────────────────────────────────────────────────────────────────

def data_version() -> dict:
    """A cheap fingerprint of ``experiments/results/``.

    The dashboard is read-only over a directory that a long experiment run is writing into.
    Polling this is how the page notices that a new run landed and offers to reload, instead
    of showing yesterday's numbers until someone thinks to refresh.
    """
    latest = 0.0
    count = 0
    for pattern in ("**/run*.json", "**/*.md", "**/*.png"):
        for path in RESULTS_ROOT.glob(pattern):
            try:
                latest = max(latest, path.stat().st_mtime)
            except OSError:
                continue
            count += 1
    return {"files": count, "mtime": round(latest), "token": f"{count}:{round(latest)}"}
