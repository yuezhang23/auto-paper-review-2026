"""Is a retrieved paper already cited by the target — and if so, where is it discussed?

This is the deterministic half of the prior-work question. For each retrieved candidate it
answers three things, with no LLM and no API call:

* **cited?** — does this work appear in the target's References, matched by inline arXiv id
  first and by title coverage second;
* **where?** — is the matched work's author-year key actually mentioned in the Baselines,
  Experiments, or Background sections, or does it only sit in the bibliography;
* **is it the target itself?** — the search does return the paper being reviewed, and counting
  that as prior work is the most embarrassing failure available here.

A close paper that is **retrieved but not cited** is the single highest-value observation for
`contextualization_relative_to_prior_work`, and a paper that is **cited but not discussed
anywhere in the body** is the classic "cited, never compared against" finding. Both dimensions'
skills currently ask the model to work these out by reading; both are computable exactly.

This module was extracted from ``eval/retrieval_overlap.py`` so the pipeline can use it. The
direction matters: ``eval`` importing ``modules`` is fine, the reverse is not, so the code had
to move rather than be imported in place. The eval's output shape is unchanged.
"""
from __future__ import annotations

import re

from review_pipeline.modules.literature.query_design import _normalize_title
from review_pipeline.modules.literature.references import reference_entries, references_block
from review_pipeline.modules.shared.titlematch import (MIN_COMPARABLE_CHARS, SAME_TITLE_RATIO,
                                                       alnum, coverage, deocr, target_title)

#: Body-section buckets, used as comparison-table columns and as the "where is it discussed"
#: trace. A section joins a bucket when its normalized title contains any of the substrings.
BODY_BUCKETS: dict[str, tuple[str, ...]] = {
    "baselines": ("baseline",),
    "experiments": ("experiment", "evaluation", "result", "ablation"),
    "background": ("related work", "related works", "background", "preliminar"),
}


def body_bucket_text(paper_structure: dict) -> dict[str, str]:
    """Concatenate the raw text of every section belonging to each body bucket."""
    out: dict[str, list[str]] = {k: [] for k in BODY_BUCKETS}
    for sec in (paper_structure or {}).get("sections", []) or []:
        norm = _normalize_title(sec.get("title", ""))
        if norm.startswith(("reference", "bibliograph")):
            continue
        for bucket, needles in BODY_BUCKETS.items():
            if any(n in norm for n in needles):
                out[bucket].append(sec.get("raw", ""))
    return {k: "\n".join(v) for k, v in out.items()}


def author_year(entry: str) -> tuple[str, str]:
    """``(first-author surname, year)`` from a reference entry.

    ``'Jie Cheng, Yingbing Chen, and Qifeng Chen. Pluto: …'`` → ``('cheng', '2024')``. The year
    taken is the *last* year-like token in the entry, because a title can contain one and the
    publication year is conventionally at the end.
    """
    first = re.split(r",| and ", entry, maxsplit=1)[0].strip()
    words = re.findall(r"[A-Za-z]+", first)
    surname = words[-1].lower() if words else ""
    years = re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", entry)
    year = re.sub(r"[a-z]$", "", years[-1]) if years else ""
    return surname, year


def mentioned(surname: str, year: str, section_text: str) -> bool:
    """Best-effort: is this author-year cited in the section?

    Matches ``Surname … year`` within ~40 characters, or ``Surname et al``. Common surnames can
    false-positive, so this is reported as a trace rather than used as a gate anywhere.
    """
    if not surname or len(surname) < 3:
        return False
    text = deocr(section_text)
    if year and re.search(rf"\b{re.escape(surname)}\b.{{0,40}}\b{re.escape(year)}\b", text):
        return True
    return bool(re.search(rf"\b{re.escape(surname)}\b\s+et\s+al", text))


def match_retrieved(
    ranked: list[dict],
    paper_md: str,
    paper_structure: dict,
    title_threshold: float = SAME_TITLE_RATIO,
) -> list[dict]:
    """One row per retrieved paper: cited?, how it matched, and where it is discussed."""
    entries = reference_entries(references_block(paper_structure))
    entries_alnum = [alnum(e) for e in entries]
    body_text = body_bucket_text(paper_structure)
    tgt_alnum = alnum(target_title(paper_md))

    rows: list[dict] = []
    for rp in ranked:
        title = rp.get("title", "") or ""
        aid = re.sub(r"v\d+$", "", (rp.get("arxiv_id", "") or ""))
        t_alnum, aid_alnum = alnum(title), alnum(aid)

        # Self-retrieval: the search returned the target paper itself.
        is_self = False
        if t_alnum and tgt_alnum:
            shorter, longer = sorted((t_alnum, tgt_alnum), key=len)
            is_self = coverage(shorter, longer) >= SAME_TITLE_RATIO

        method, matched_entry, best_cov = "none", "", 0.0
        for entry, e_alnum in zip(entries, entries_alnum):
            if aid_alnum and aid_alnum in e_alnum:
                method, matched_entry, best_cov = "arxiv_id", entry, 1.0
                break
            if len(t_alnum) >= MIN_COMPARABLE_CHARS:
                cov = coverage(t_alnum, e_alnum)
                if cov > best_cov:
                    best_cov, matched_entry = cov, entry
        if method == "none" and best_cov >= title_threshold:
            method = "title"

        cited = method != "none"
        sections = {"references": cited, "baselines": False,
                    "experiments": False, "background": False}
        if cited and matched_entry:
            surname, year = author_year(matched_entry)
            for bucket in BODY_BUCKETS:
                sections[bucket] = mentioned(surname, year, body_text.get(bucket, ""))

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


def cited_flags(ranked: list[dict], paper_md: str, paper_structure: dict) -> dict[str, dict]:
    """``{arxiv_id: row}`` — :func:`match_retrieved` keyed for lookup.

    The form Stage 9b wants: given a candidate id, is it cited, how was that decided, and which
    body sections discuss it. Version suffixes are stripped from the key, matching the ids
    ``arxiv_client`` and the ledger use.
    """
    return {row["arxiv_id"]: row
            for row in match_retrieved(ranked, paper_md, paper_structure)}
