"""
Eval for Modules 1-3: does Module 3's retrieved related work already appear in the
target paper's own citations?

For each paper this runs the pipeline's front end live, in sequence:
  * Module 1 (paper_md)         — read the source markdown directly.
  * Module 2 (paper_structure)  — deterministic section split (no LLM).
  * Module 3 (ranked_papers)    — query generation → Tavily search → arXiv metadata →
                                  relevance ranking (makes API calls).

There is no cached-output path: every paper is evaluated by running Modules 1-3 from
scratch. (The pipeline's own per-stage cache under ``config.CACHE_DIR`` is still honored,
so reruns are cheap; ``--overwrite`` recomputes everything from scratch — see below.)

Each retrieved paper is matched against the target paper's References list (by inline
arXiv id, then by title) to decide whether it is *already cited*. Cited papers are then
traced into the body sections (Baselines / Experiments / Background) via their
author-year citation key, so the table shows *where* each retrieved work is discussed.
Retrievals that are the target paper itself are detected and excluded from the stats.

The headline metric is the **overlap rate**: the share of retrieved papers the authors
already cite (a ground-truth-free proxy for retrieval precision); the remainder is the
"new" related work the search surfaced.

Outputs (to ``eval/out/``): a machine-readable ``retrieval_overlap.json`` and a
human-readable comparison table ``retrieval_overlap.md``.

Results always **accumulate** into one output file: a run (single ``--markdown`` file or a
whole ``--samples-dir``/``--ids`` batch) never erases entries for papers it didn't evaluate,
and new papers are appended. A paper already present in the output is **left untouched**
(and its Modules 1-3 run is skipped) unless ``--overwrite`` is passed, which recomputes it
from scratch (ignoring the per-stage cache) and replaces its entry.

Run:
    python -m saas.review.pipeline.eval.retrieval_overlap
    python -m saas.review.pipeline.eval.retrieval_overlap --ids 539 --title-threshold 0.9
    python -m saas.review.pipeline.eval.retrieval_overlap --markdown path/to/paper.md
    # re-evaluate a paper already in the output, replacing its entry:
    python -m saas.review.pipeline.eval.retrieval_overlap --markdown path/to/paper.md --overwrite
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from saas.review.pipeline.modules.literature.query_design import _normalize_title

logger = logging.getLogger(__name__)

_SAMPLES_DIR = Path(__file__).parent.parent / "data" / "samples"
_OUT_DIR = Path(__file__).parent / "out"

# Body-section buckets used as comparison-table columns. A section is assigned to a
# bucket when its normalized title contains any of the substrings.
_BODY_BUCKETS: dict[str, tuple[str, ...]] = {
    "baselines": ("baseline",),
    "experiments": ("experiment", "evaluation", "result", "ablation"),
    "background": ("related work", "related works", "background", "preliminar"),
}


# ─── Normalization helpers ────────────────────────────────────────────────────
def _alnum(s: str) -> str:
    """Collapse to lowercase alphanumerics — uniformly absorbs OCR hyphenation
    ('learning- based'), spacing, and punctuation so titles/ids compare cleanly."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _deocr(s: str) -> str:
    """Lowercase + repair OCR word-break hyphenation, keeping word boundaries
    (used for author-year proximity search in body text)."""
    return re.sub(r"\s+", " ", (s or "").replace("- ", "").lower())


def _coverage(needle: str, haystack: str) -> float:
    """Fraction of ``needle`` covered by matching blocks against ``haystack``.
    1.0 on containment; degrades gracefully with small OCR errors. Robust to the
    extra author/venue text surrounding a title in a reference entry."""
    if not needle:
        return 0.0
    sm = SequenceMatcher(None, needle, haystack, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(needle)


# ─── Section access ───────────────────────────────────────────────────────────
def _references_block(paper_structure: dict) -> str:
    for sec in paper_structure.get("sections", []):
        if _normalize_title(sec.get("title", "")).startswith(("reference", "bibliograph")):
            return sec.get("raw", "")
    return ""


def _body_bucket_text(paper_structure: dict) -> dict[str, str]:
    """Concatenate the raw text of every section belonging to each body bucket."""
    out: dict[str, list[str]] = {k: [] for k in _BODY_BUCKETS}
    for sec in paper_structure.get("sections", []):
        norm = _normalize_title(sec.get("title", ""))
        if norm.startswith(("reference", "bibliograph")):
            continue
        for bucket, needles in _BODY_BUCKETS.items():
            if any(n in norm for n in needles):
                out[bucket].append(sec.get("raw", ""))
    return {k: "\n".join(v) for k, v in out.items()}


def _target_title(paper_md: str) -> str:
    """The paper's own title — first level-1 markdown heading, else first non-empty line."""
    m = re.search(r"^#\s+(.+)$", paper_md, re.MULTILINE)
    if m:
        return m.group(1).strip()
    for line in paper_md.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _reference_entries(refs_block: str) -> list[str]:
    """Split the References block into individual entries (blank-line separated),
    dropping the header line and OCR page-split markers."""
    cleaned = re.sub(r"<---\s*Page Split\s*--->", "", refs_block)
    cleaned = re.sub(r"^\s*#+\s*references\s*$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    entries = [e.strip() for e in re.split(r"\n\s*\n", cleaned)]
    return [e for e in entries if len(e) > 20]


# ─── Author-year key + body-mention detection ─────────────────────────────────
def _author_year(entry: str) -> tuple[str, str]:
    """Extract (first-author surname, year) from a reference entry.
    'Jie Cheng, Yingbing Chen, and Qifeng Chen. Pluto: ...' -> ('cheng', '2024')."""
    first = re.split(r",| and ", entry, maxsplit=1)[0].strip()
    words = re.findall(r"[A-Za-z]+", first)
    surname = words[-1].lower() if words else ""
    years = re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", entry)  # last year-like token
    year = re.sub(r"[a-z]$", "", years[-1]) if years else ""
    return surname, year


def _mentioned(surname: str, year: str, section_text: str) -> bool:
    """Best-effort: is this author-year cited in the section? Matches 'Surname ... year'
    (within ~40 chars) or 'Surname et al'. Common surnames can false-positive."""
    if not surname or len(surname) < 3:
        return False
    text = _deocr(section_text)
    if re.search(rf"\b{re.escape(surname)}\b.{{0,40}}\b{re.escape(year)}\b", text) and year:
        return True
    return bool(re.search(rf"\b{re.escape(surname)}\b\s+et\s+al", text))


# ─── Per-retrieved-paper matching ─────────────────────────────────────────────
def match_retrieved(
    ranked: list[dict],
    paper_md: str,
    paper_structure: dict,
    title_threshold: float,
) -> list[dict]:
    refs_block = _references_block(paper_structure)
    entries = _reference_entries(refs_block)
    entries_alnum = [_alnum(e) for e in entries]
    body_text = _body_bucket_text(paper_structure)
    tgt_alnum = _alnum(_target_title(paper_md))

    rows: list[dict] = []
    for rp in ranked:
        title = rp.get("title", "") or ""
        aid = re.sub(r"v\d+$", "", (rp.get("arxiv_id", "") or ""))  # version-strip
        t_alnum, aid_alnum = _alnum(title), _alnum(aid)

        # Self-retrieval: the search returned the target paper itself.
        is_self = False
        if t_alnum and tgt_alnum:
            shorter, longer = sorted((t_alnum, tgt_alnum), key=len)
            is_self = _coverage(shorter, longer) >= 0.9

        method, matched_entry, best_cov = "none", "", 0.0
        for entry, e_alnum in zip(entries, entries_alnum):
            if aid_alnum and aid_alnum in e_alnum:
                method, matched_entry, best_cov = "arxiv_id", entry, 1.0
                break
            if len(t_alnum) >= 15:
                cov = _coverage(t_alnum, e_alnum)
                if cov > best_cov:
                    best_cov, matched_entry = cov, entry
        if method == "none" and best_cov >= title_threshold:
            method = "title"

        cited = method != "none"
        sections = {"references": cited, "baselines": False,
                    "experiments": False, "background": False}
        if cited and matched_entry:
            surname, year = _author_year(matched_entry)
            for bucket in _BODY_BUCKETS:
                sections[bucket] = _mentioned(surname, year, body_text.get(bucket, ""))

        rows.append({
            "arxiv_id": aid,
            "title": title,
            "relevance_score": rp.get("relevance_score"),
            "relationship_type": rp.get("relationship_type"),
            "is_self": is_self,
            "cited": cited and not is_self,
            "match_method": method,
            "title_coverage": round(best_cov, 3),
            "matched_reference": (matched_entry[:300] if cited else ""),
            "sections": sections,
        })
    return rows


# ─── Live Modules 1-3 runner ──────────────────────────────────────────────────
def run_modules_1_3(stem: str, md_path: Path, force_rerun: bool = False) -> dict:
    """Run Modules 1-3 in sequence for one paper and return ``ctx.data``.

    Builds the real pipeline context (shared clients + per-stage cache under
    ``config.CACHE_DIR``) and runs Module 1 (Markdown) → Module 2 (Section
    Parsing) → Module 3 (Literature Search). The returned blackboard holds
    ``paper_md``, ``paper_structure`` and ``ranked_papers``. Makes API calls
    (query generation, Tavily search, relevance ranking).
    """
    from saas.review.pipeline.infra import config
    from saas.review.pipeline.infra.cache import StageCache
    from saas.review.pipeline.infra.clients import PipelineClients
    from saas.review.pipeline.modules import PipelineContext
    from saas.review.pipeline.modules.markdown import MarkdownModule
    from saas.review.pipeline.modules.sections import SectionParseModule
    from saas.review.pipeline.modules.literature import LiteratureSearchModule

    ctx = PipelineContext(
        paper_id=stem,
        cache_key=stem,
        cache=StageCache(stem, config.CACHE_DIR),
        clients=PipelineClients.build(),
        force_rerun=force_rerun,
        markdown_path=md_path,
    )
    MarkdownModule().run(ctx)          # 1 → paper_md
    SectionParseModule().run(ctx)      # 2 → paper_structure
    LiteratureSearchModule().run(ctx)  # 3 → ranked_papers (+ arxiv_metadata)

    # The full candidate pool Tavily surfaced — Module 3's ``extract_arxiv_ids`` over the cached
    # ``search_results``, capped to ``MAX_RELATED_CANDIDATES`` (≈20), i.e. the ids that entered
    # relevance ranking before it narrowed to the top-K. Recorded so the eval JSON keeps the
    # original ~20 retrieved ids, not just the ranked survivors.
    from saas.review.pipeline.modules.literature.literature import extract_arxiv_ids

    search_results = ctx.cache.load("search_results") if ctx.cache.exists("search_results") else []
    ctx.data["tavily_candidate_arxiv_ids"] = extract_arxiv_ids(search_results)[:config.MAX_RELATED_CANDIDATES]
    return ctx.data


def evaluate(
    samples_dir: Path,
    ids: list[str] | None,
    limit: int | None,
    title_threshold: float,
    md_paths: dict[str, Path] | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict:
    # ``md_paths`` (stem -> markdown path) overrides the samples-dir lookup — used for
    # single-file input where the markdown can live anywhere. Otherwise fall back to
    # every ``<samples_dir>/<stem>.md``.
    #
    # ``output_dir`` (optional): when set, the JSON + markdown outputs are (re)written after
    # every paper completes, so a long batch shows partial results on the fly and survives an
    # interruption. Each write reflects all papers finished so far.
    #
    # Results always accumulate: the existing ``retrieval_overlap.json`` is seeded in first, so
    # this run never erases entries for papers it doesn't touch. A paper already present is
    # skipped (its Modules 1-3 run is not re-executed) unless ``overwrite`` is set, in which
    # case it is re-evaluated — recomputed from scratch, ignoring the per-stage cache — and its
    # entry replaced.
    if md_paths:
        stems = ids or sorted(md_paths)
    else:
        stems = ids or sorted(p.stem for p in samples_dir.glob("*.md"))
    if limit is not None:
        stems = stems[:limit]

    papers: dict[str, dict] = {}
    if output_dir is not None:
        prior_json = output_dir / "retrieval_overlap.json"
        if prior_json.exists():
            try:
                prior = json.loads(prior_json.read_text(encoding="utf-8"))
                papers.update(prior.get("papers", {}))
                logger.info("loaded %d prior paper(s) from %s", len(papers), prior_json.name)
            except (OSError, json.JSONDecodeError) as exc:  # corrupt/missing → start fresh
                logger.warning("could not read %s (%s); starting fresh", prior_json, exc)
    for stem in stems:
        if stem in papers and not overwrite:
            logger.info("%s: already in output, skipping (use --overwrite to re-evaluate)", stem)
            continue
        md_path = md_paths[stem] if md_paths and stem in md_paths else samples_dir / f"{stem}.md"
        if not md_path.exists():
            logger.warning("Skipping %s: no markdown at %s", stem, md_path)
            continue

        logger.info("%s: running Modules 1-3 (this makes API calls)…", stem)
        try:
            # ``overwrite`` also forces a from-scratch recompute (ignore the per-stage cache).
            data = run_modules_1_3(stem, md_path, force_rerun=overwrite)
        except Exception as exc:  # noqa: BLE001 — surface any stage failure, keep going
            logger.warning("Skipping %s: Modules 1-3 run failed: %s", stem, exc)
            continue

        paper_md = data["paper_md"]
        paper_structure = data.get("paper_structure") or {}
        ranked = data.get("ranked_papers") or []
        rows = match_retrieved(ranked, paper_md, paper_structure, title_threshold)

        non_self = [r for r in rows if not r["is_self"]]
        num_cited = sum(1 for r in non_self if r["cited"])
        tavily_ids = data.get("tavily_candidate_arxiv_ids", [])
        papers[stem] = {
            "num_ranked": len(rows),
            "num_self": sum(1 for r in rows if r["is_self"]),
            "num_effective": len(non_self),
            "num_cited": num_cited,
            "num_novel": len(non_self) - num_cited,
            "overlap_rate": round(num_cited / len(non_self), 3) if non_self else 0.0,
            # The original candidate pool from the Tavily search (≈20 arXiv ids, pre-ranking).
            "num_tavily_candidates": len(tavily_ids),
            "tavily_arxiv_ids": tavily_ids,
            "sections_detected": [
                s.get("title", "") for s in paper_structure.get("sections", [])
            ],
            "ranked": rows,
        }
        logger.info("%s: %d retrieved, %d self, %d cited, overlap %.0f%%",
                    stem, len(rows), papers[stem]["num_self"], num_cited,
                    100 * papers[stem]["overlap_rate"])

        # Flush partial results after each paper so the output updates on the fly.
        if output_dir is not None:
            jp, _ = _write_outputs(
                _result_dict(papers, title_threshold, samples_dir), output_dir
            )
            logger.info("  → updated %s (%d papers so far)", jp.name, len(papers))

    return _result_dict(papers, title_threshold, samples_dir)


def _result_dict(papers: dict, title_threshold: float, samples_dir: Path) -> dict:
    return {
        "config": {"title_threshold": title_threshold, "samples_dir": str(samples_dir)},
        "papers": papers,
        "summary": _summary(papers),
    }


def _write_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    """Write the JSON + markdown outputs, returning their paths. Called after each paper
    (incremental, on-the-fly updates) and can be called once at the end for the same effect."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "retrieval_overlap.json"
    md_path = output_dir / "retrieval_overlap.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    return json_path, md_path


def _summary(papers: dict) -> dict:
    tot_eff = sum(p["num_effective"] for p in papers.values())
    tot_cited = sum(p["num_cited"] for p in papers.values())
    return {
        "papers": len(papers),
        "total_retrieved": sum(p["num_ranked"] for p in papers.values()),
        "total_self": sum(p["num_self"] for p in papers.values()),
        "total_effective": tot_eff,
        "total_cited": tot_cited,
        "total_novel": tot_eff - tot_cited,
        "overall_overlap_rate": round(tot_cited / tot_eff, 3) if tot_eff else 0.0,
    }


# ─── Comparison-table rendering ───────────────────────────────────────────────
def _check(b: bool) -> str:
    return "✓" if b else ""


def render_markdown(result: dict) -> str:
    s = result["summary"]
    lines = [
        "# Retrieval↔citation overlap (Modules 1–3)",
        "",
        "Do Module 3's retrieved related papers already appear in the target paper's own "
        "citations? `cited?` = matched in References (by arXiv id or title); the section "
        "columns show where that work is discussed (author-year, best-effort). Self-retrievals "
        "(the target paper itself) are excluded from the stats.",
        "",
        f"- Papers evaluated: **{s['papers']}**",
        f"- Retrieved (excl. self): **{s['total_effective']}**  —  "
        f"self-retrievals: {s['total_self']}",
        f"- Already cited: **{s['total_cited']}**  —  new/uncited: **{s['total_novel']}**",
        f"- Overall overlap rate: **{100 * s['overall_overlap_rate']:.1f}%**",
        "",
        "## Summary by paper",
        "",
        "| paper | #retrieved | #self | #cited | overlap % | #novel |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stem, p in result["papers"].items():
        lines.append(
            f"| {stem} | {p['num_effective']} | {p['num_self']} | {p['num_cited']} | "
            f"{100 * p['overlap_rate']:.0f}% | {p['num_novel']} |"
        )

    lines += ["", "## Detail by paper", ""]
    for stem, p in result["papers"].items():
        lines += [
            f"### {stem}  —  overlap {100 * p['overlap_rate']:.0f}% "
            f"({p['num_cited']}/{p['num_effective']} cited)",
            "",
            "| retrieved paper | arxiv_id | rel | cited? | via | References | "
            "Baselines | Experiments | Background |",
            "|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|",
        ]
        for r in p["ranked"]:
            title = (r["title"] or "*(untitled)*").replace("|", "\\|")
            if len(title) > 70:
                title = title[:67] + "..."
            if r["is_self"]:
                title += " *(self)*"
            sec = r["sections"]
            cited_mark = "—" if r["is_self"] else _check(r["cited"])
            via = "" if r["is_self"] else (r["match_method"] if r["cited"] else "")
            lines.append(
                f"| {title} | {r['arxiv_id']} | {r['relevance_score']} | {cited_mark} | "
                f"{via} | {_check(sec['references'])} | {_check(sec['baselines'])} | "
                f"{_check(sec['experiments'])} | {_check(sec['background'])} |"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Eval Modules 1-3: overlap between retrieved related work and the "
                    "paper's own citations. Emits a comparison table."
    )
    parser.add_argument("--markdown", type=Path, default=None,
                        help="Single paper markdown file to evaluate (its stem is the paper "
                             "id). Overrides --samples-dir.")
    parser.add_argument("--samples-dir", type=Path, default=_SAMPLES_DIR,
                        help="Directory of paper markdown files (default: data/samples).")
    parser.add_argument("--output-dir", type=Path, default=_OUT_DIR,
                        help="Output directory (default: eval/out).")
    parser.add_argument("--ids", nargs="*", default=None,
                        help="Subset of paper ids to evaluate (default: all in samples-dir).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of papers to evaluate.")
    parser.add_argument("--title-threshold", type=float, default=0.90,
                        help="Min title-coverage ratio for a title (non-arxiv) match.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-evaluate papers already present in the output file, recomputing "
                             "Modules 1-3 from scratch (ignoring the per-stage cache) and "
                             "replacing their entries. By default results accumulate: existing "
                             "entries are kept and already-evaluated papers are skipped.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # Single-file mode: map the file's stem -> its path so the markdown can live anywhere.
    md_paths = None
    if args.markdown is not None:
        if not args.markdown.exists():
            raise SystemExit(f"No markdown file at {args.markdown}")
        md_paths = {args.markdown.stem: args.markdown}

    # ``output_dir`` is passed through so outputs are (re)written after every paper on the fly.
    result = evaluate(
        samples_dir=args.samples_dir,
        ids=args.ids,
        limit=args.limit,
        title_threshold=args.title_threshold,
        md_paths=md_paths,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    if not result["papers"]:
        raise SystemExit("No papers evaluated (missing markdown, or Modules 1-3 failed).")

    # Final write (identical to the last on-the-fly update; also covers any edge case).
    json_path, md_path = _write_outputs(result, args.output_dir)

    s = result["summary"]
    print(f"\nEvaluated {s['papers']} papers | retrieved(excl. self) {s['total_effective']} | "
          f"cited {s['total_cited']} | overlap {100 * s['overall_overlap_rate']:.1f}%")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
