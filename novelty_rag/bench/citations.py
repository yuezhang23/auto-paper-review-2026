"""Stage 4 of the oracle: where does each gold work sit relative to the target paper?

Three-way, and the third way is why the benchmark means anything.

Paper 505's reviewer wrote *"major ideas are also present in FineFilter, SCMRAG, and SIM-RAG.
Authors need to cite these works."* Its markdown mentions FineFilter **ten times** — in an
appendix section added *in response*, still containing the sentence *"In the revised version, we
will explicitly acknowledge them as concurrent work."* Scoring retrieval on that target would
measure whether a system can read the input it was given.

- ``named_in_body`` — the paper discusses it by name **anywhere the system can read**, appendix
  included. Retrieval is void; quarantined from every denominator and reported.
- ``cited_only``   — in the bibliography, not engaged. A *contextualization* failure. Retrieval
  here is nearly free, so it measures bibliography parsing rather than novelty search.
- ``absent``       — nowhere. A genuine scoop, and the only stratum that measures what this
  system adds.
- ``unknown``      — no parseable reference block, so we cannot tell ``cited_only`` from
  ``absent``. A real bucket, reported, **never folded into ``absent``** — a bibliography the
  converter mangled would otherwise inflate the one stratum we care most about.

Every verdict records *which probe fired* in ``citation_evidence``, so a human auditing the gold
set can see whether a match was an arXiv id, a title, or a bare name — and overrule it.
"""
from __future__ import annotations

import re
from typing import Sequence

from novelty_rag.bench import CITATIONS_VERSION

#: A title shorter than this cannot be matched safely by substring — "GNN" is inside
#: "GNNExplainer". Matches ``titlematch.MIN_COMPARABLE_CHARS``, which exists for the same reason.
MIN_TITLE_CHARS = 15

#: Below this a bare name is not probed at all. "SAM", "GPT" and "[1]" would each fire on
#: hundreds of unrelated spans, and a false ``named_in_body`` silently deletes a gold from the
#: headline denominator — the failure direction that flatters the retriever.
MIN_NAME_CHARS = 4

#: A bibliography with fewer entries than this is not evidence of absence. Borrowed from
#: ``cutoff.MIN_REF_IDS``, which picked 8 for the same reason: below it, the converter probably
#: mangled the section rather than the authors having cited almost nothing.
MIN_GOOD_REFERENCES = 8

_ARXIV_IN_TEXT = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")


def _alnum(text: str) -> str:
    """Lowercase alphanumerics only — absorbs OCR hyphenation and reflowed line breaks."""
    from review_pipeline.modules.shared import titlematch

    return titlematch.alnum(text)


def paper_parts(paper_md: str) -> dict:
    """Split the paper into the two regions this stage distinguishes.

    ``body`` is everything the system could read *including* appendices, because that is the
    question — is the answer already in the input? ``references`` is the bibliography alone.
    Uses the repo's own deterministic splitter so "what counts as a section" has one definition.
    """
    from review_pipeline.modules.literature import references as refs
    from review_pipeline.modules.sections import extract_sections

    structure = extract_sections(paper_md)
    refs_block = refs.references_block(structure)
    entries = refs.reference_entries(refs_block) if refs_block else []

    body = paper_md
    if refs_block:
        # Remove the bibliography wherever it sits. A paper with the references before the
        # appendix (common) would otherwise have its appendix counted as bibliography or vice
        # versa depending on which heading came first.
        body = body.replace(refs_block, "\n")

    return {
        "body": body,
        "references_text": refs_block,
        "reference_entries": entries,
        "reference_arxiv_ids": refs.extract_reference_arxiv_ids(structure),
        "n_sections": len(structure.get("sections") or []),
    }


def reference_quality(parts: dict) -> str:
    """``good`` / ``thin`` / ``absent`` — how much the citation split can be trusted here."""
    n = len(parts.get("reference_entries") or [])
    if n == 0:
        return "absent"
    return "good" if n >= MIN_GOOD_REFERENCES else "thin"


def _name_hits(name: str, text: str) -> bool:
    """Word-boundary, case-insensitive match of a bare name."""
    if len(name) < MIN_NAME_CHARS:
        return False
    return re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) is not None


def _title_hits(title: str, text_alnum: str) -> bool:
    if len(_alnum(title)) < MIN_TITLE_CHARS:
        return False
    return _alnum(title) in text_alnum


def _id_hits(arxiv_id: str, text: str, known_ids: Sequence[str]) -> bool:
    if not arxiv_id:
        return False
    if arxiv_id in {str(i) for i in known_ids}:
        return True
    return any(m.group(1) == arxiv_id for m in _ARXIV_IN_TEXT.finditer(text))


def classify(target: dict, resolution: dict, parts: dict) -> tuple[str, dict]:
    """Where one gold work sits. Returns ``(citation_status, evidence)``.

    The probes run body-first, then references. An unresolved target still gets probed by its
    raw name — a reviewer naming ``FineFilter`` tells us the paper does or does not discuss
    ``FineFilter`` regardless of whether we managed to find the paper behind the name.
    """
    body = parts["body"]
    body_alnum = _alnum(body)
    refs_text = parts["references_text"]
    refs_alnum = _alnum(refs_text)

    name = str(target.get("raw_name") or "").strip()
    title = str(resolution.get("title") or "").strip()
    arxiv_id = str(resolution.get("arxiv_id") or "").strip()

    evidence: dict = {"probes": [], "reference_quality": reference_quality(parts)}

    def probe(region: str, text: str, text_alnum: str, known_ids: Sequence[str]) -> str | None:
        for kind, fired in (
            ("arxiv_id", _id_hits(arxiv_id, text, known_ids)),
            ("title", _title_hits(title, text_alnum)),
            ("name", _name_hits(name, text)),
        ):
            if fired:
                evidence["probes"].append({"region": region, "matched_by": kind})
                return kind
        return None

    if probe("body", body, body_alnum, ()) is not None:
        return "named_in_body", evidence

    if evidence["reference_quality"] == "absent":
        # No parseable bibliography: we genuinely cannot distinguish cited from absent. Saying
        # "absent" here would inflate the headline stratum with parser failures.
        return "unknown", evidence

    if probe("references", refs_text, refs_alnum,
             parts.get("reference_arxiv_ids") or ()) is not None:
        return "cited_only", evidence

    return "absent", evidence


def summarize(statuses: Sequence[str]) -> dict:
    counts: dict[str, int] = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    return {
        "n": len(statuses),
        "by_status": dict(sorted(counts.items())),
        "citations_version": CITATIONS_VERSION,
    }
