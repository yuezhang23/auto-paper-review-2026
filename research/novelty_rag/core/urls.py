"""Pull paper identifiers out of prose, deterministically.

Reviewers cite by link constantly. Paper 585's committee wrote twelve URLs — arXiv abs pages,
arXiv PDFs, OpenReview forums — and each one is an exact identity for a work someone claimed
anticipates the paper. A link is the strongest signal in the whole corpus: it needs no search, no
fuzzy title match, and no judgement.

**This is regex, not a model, and that is the point.** ``MINE_TOOL`` does ask the model for an
``arxiv_id_hint``, and it half-works — on paper 585 it recovered 8 of 12 links, because a URL is
not literally "an arXiv id the reviewer wrote" and the instruction is ambiguous at the edges. The
package's own discipline says ids are assigned by our code and never by the model; this closes the
last place that was not true.

Five identifier kinds, chosen by what actually appears in these reviews:

===============  ====================================================================
``arxiv``        ``arxiv.org/abs/2410.05229``, ``/pdf/2404.06209v2``, ``/html/2505.03019v1``,
                 ``arXiv:1903.02380``
``doi``          ``doi.org/10.1162/tacl_a_00276``, ``doi:10.…``, a bare ``10.xxxx/…``
``acl``          ``aclanthology.org/2023.acl-long.1``
``openreview``   ``openreview.net/forum?id=…``, ``/pdf?id=…``
``corpus``       ``semanticscholar.org/…/CorpusID:220265661``
===============  ====================================================================

Bare arXiv ids are matched too, but **only in the ``arXiv:`` form**. A bare ``2410.05229`` is
indistinguishable from a section number, a date range or a hyperparameter, and a false identity is
far worse than a missing one: it points recall confidently at the wrong paper and the miss becomes
invisible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

#: Ordered by trustworthiness of the *match*, not of the identifier scheme. An id read out of a
#: full URL is unambiguous; one read out of an ``arXiv:`` prefix is nearly so; a bare DOI is a
#: pattern that occasionally fires on something else.
KINDS: tuple[str, ...] = ("arxiv", "doi", "acl", "openreview", "corpus")

_ARXIV_NEW = r"\d{4}\.\d{4,5}"
_ARXIV_OLD = r"[a-z-]+(?:\.[A-Z]{2})?/\d{7}"

_PATTERNS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    # arXiv, from a URL. ``html`` is not optional decoration: arXiv now serves an HTML rendering
    # at ``/html/<id>v1`` and web search overwhelmingly prefers it to the PDF — on a live Tavily
    # probe, 8 of 10 arxiv.org hits were ``/html/`` and every one of them was being dropped as
    # unidentifiable. Trailing ".pdf" and "vN" are stripped.
    ("arxiv", re.compile(
        rf"arxiv\.org/(?:abs|pdf|html|format|ps)/(?P<id>{_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?"
        rf"(?:\.pdf)?",
        re.IGNORECASE), 100),
    # arXiv, from the "arXiv:2410.05229" form a reviewer types inline.
    ("arxiv", re.compile(rf"arxiv[:\s]\s*(?P<id>{_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?",
                         re.IGNORECASE), 90),
    # Greedy, because an anthology id is full of dots — ``2023.acl-long.1``, ``2020.emnlp-main.550``
    # — and a non-greedy match with a ``\b`` terminator stops dead at the first one and yields
    # ``2023``. The trailing ``/`` or ``.pdf`` is trimmed in :func:`_clean` instead.
    ("acl", re.compile(r"aclanthology\.org/(?P<id>[A-Za-z0-9][\w.\-]*)", re.IGNORECASE), 80),
    ("openreview", re.compile(r"openreview\.net/(?:forum|pdf|references)\?id=(?P<id>[\w\-]+)",
                              re.IGNORECASE), 80),
    ("corpus", re.compile(r"CorpusI[dD][:=]\s*(?P<id>\d+)"), 70),
    ("doi", re.compile(r"(?:doi\.org/|doi[:\s]\s*)(?P<id>10\.\d{4,9}/[^\s\"'<>)\]},;]+)",
                       re.IGNORECASE), 60),
    # A bare DOI, last: the pattern is distinctive enough to be worth having and loose enough
    # that anything matching it earlier should win.
    ("doi", re.compile(r"(?<![\w./])(?P<id>10\.\d{4,9}/[^\s\"'<>)\]},;]+)"), 50),
)

#: Trailing punctuation a reviewer's sentence leaves glued to an identifier.
_TRAILING = ".,;:)]}>'\"…"


@dataclass(frozen=True)
class PaperRef:
    """One identifier found in text, with where it was found."""

    kind: str
    value: str
    start: int
    end: int
    matched: str

    @property
    def key(self) -> str:
        """The ``CanonicalId``-compatible key, where one exists.

        ``acl`` and ``openreview`` have no ``CanonicalId`` kind — they are lookup handles, not
        identities — so they return ``""`` and the caller resolves them to a real identity first.
        """
        if self.kind == "arxiv":
            return f"arxiv:{self.value}"
        if self.kind == "doi":
            return f"doi:{self.value}"
        if self.kind == "corpus":
            return f"corpus:{self.value}"
        return ""

    def to_dict(self) -> dict:
        return {"kind": self.kind, "value": self.value, "matched": self.matched}


def _clean(kind: str, raw: str) -> str:
    value = raw.strip().rstrip(_TRAILING)
    if kind == "acl":
        return re.sub(r"\.pdf$", "", value.rstrip("/"), flags=re.IGNORECASE)
    if kind == "arxiv":
        from novelty_rag.core.ids import normalize_arxiv

        return normalize_arxiv(value)
    if kind == "doi":
        from novelty_rag.core.ids import normalize_doi

        return normalize_doi(value)
    return value


def extract(text: str) -> list[PaperRef]:
    """Every identifier in ``text``, in document order, de-overlapped by trustworthiness.

    Overlap is the whole difficulty: ``https://doi.org/10.48550/arXiv.2410.05229`` matches the DOI
    pattern *and* contains an arXiv id, and ``arxiv.org/abs/2410.05229`` matches both arXiv
    patterns. Higher-priority matches claim their span first and lower ones are dropped where they
    overlap, so one link yields one reference rather than three.
    """
    if not text:
        return []
    found: list[tuple[int, PaperRef]] = []
    claimed: list[tuple[int, int]] = []

    for kind, pattern, priority in sorted(_PATTERNS, key=lambda p: -p[2]):
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < c_end and c_start < end for c_start, c_end in claimed):
                continue
            value = _clean(kind, match.group("id"))
            if not value:
                continue
            claimed.append((start, end))
            found.append((priority, PaperRef(kind=kind, value=value, start=start, end=end,
                                             matched=match.group(0))))
    return [ref for _, ref in sorted(found, key=lambda pair: (pair[1].start, -pair[0]))]


def first(text: str, kinds: tuple[str, ...] = KINDS) -> PaperRef | None:
    """The first identifier of an acceptable kind, or ``None``."""
    return next((r for r in extract(text) if r.kind in kinds), None)


# ── attributing an identifier to the referent it belongs to ───────────────────────
#
# A review holds twelve links and names five works. Guessing wrong is worse than not guessing:
# a misattributed id resolves confidently to the wrong paper and puts it in the recall
# denominator, where nothing downstream can detect it. So each tier below is narrower than it
# could be, and the tier that fired is recorded.

#: How far after a name a URL may sit and still be considered its citation.
PROXIMITY_WINDOW = 240

_MARKER = re.compile(r"\[(\d{1,2})\]")

#: ``[Oren et al. 2023](https://openreview.net/pdf?id=KS8mIvetg2)`` — OpenReview renders reviews
#: as markdown and reviewers use it constantly. The binding between name and link is *explicit*,
#: which makes this the one attribution tier as trustworthy as an id inside the name itself.
_MD_LINK = re.compile(r"\[([^\]]{2,200})\]\(\s*(<)?(?P<url>[^\s)<>]+)")


def _norm(text: str) -> str:
    return "".join(ch.lower() for ch in text if ch.isalnum())


def attribute(raw_name: str, reviewer_text: str,
              kinds: tuple[str, ...] = KINDS) -> tuple[PaperRef | None, str]:
    """Find the identifier a reviewer attached to one named work.

    Returns ``(ref, how)`` where ``how`` is ``in_name`` / ``markdown_link`` /
    ``reference_marker`` / ``proximity`` / ``none``, in decreasing confidence.
    """
    # Tier 1 — the id is inside the name the model returned. Nothing to attribute.
    if ref := first(raw_name, kinds):
        return ref, "in_name"

    if not reviewer_text:
        return None, "none"

    # Tier 2 — "[Oren et al. 2023](https://openreview.net/pdf?id=…)". OpenReview renders reviews
    # as markdown, so this is how a reviewer most often attaches a link to a name, and the
    # binding is explicit rather than inferred. It must run before proximity: two markdown-linked
    # works one sentence apart put both URLs inside the proximity window, and that tier then
    # correctly refuses to guess — losing a citation that was never ambiguous in the first place.
    if ref := _from_markdown_link(raw_name, reviewer_text, kinds):
        return ref, "markdown_link"

    # Tier 3 — "[3] Some Title" plus, further down, "[3] Some Title (https://arxiv.org/abs/…)".
    # This is how reviewers actually write reference lists, and it is exact.
    if marker := _MARKER.match(raw_name.strip()):
        if ref := _from_reference_entry(marker.group(1), reviewer_text, kinds):
            return ref, "reference_marker"

    # Tier 4 — the name appears in the text and exactly one id sits just after it.
    if ref := _from_proximity(raw_name, reviewer_text, kinds):
        return ref, "proximity"

    return None, "none"


def _from_markdown_link(raw_name: str, text: str, kinds: tuple[str, ...]) -> PaperRef | None:
    """The URL of a ``[link text](url)`` whose link text *is* this referent.

    Matched on the normalized link text rather than a substring, in both directions: the model
    returns ``Oren et al. 2023`` for a link written ``[Oren et al. 2023]`` (equal), and
    ``Detecting Overfitting via Adversarial Examples`` for one written
    ``[1] Detecting Overfitting via Adversarial Examples`` (contained). Requiring an exact string
    match would miss both.
    """
    wanted = _norm(raw_name)
    if len(wanted) < 4:
        return None
    for match in _MD_LINK.finditer(text):
        label = _norm(match.group(1))
        if not label:
            continue
        if not (label == wanted or wanted in label or label in wanted):
            continue
        if ref := first(match.group("url"), kinds):
            return ref
    return None


def _from_reference_entry(number: str, text: str, kinds: tuple[str, ...]) -> PaperRef | None:
    """Ids inside the ``[n] …`` entry of the reviewer's reference list.

    Scans occurrences of ``[n]`` last-first: a reference list sits at the end of a review, while
    the earlier occurrences are in-prose call-outs that carry no URL.
    """
    occurrences = [m for m in re.finditer(rf"\[{re.escape(number)}\]", text)]
    for match in reversed(occurrences):
        entry_start = match.end()
        following = _MARKER.search(text, entry_start)
        entry = text[entry_start:following.start() if following else len(text)]
        if ref := first(entry, kinds):
            return ref
    return None


def _from_proximity(raw_name: str, text: str, kinds: tuple[str, ...]) -> PaperRef | None:
    """One id within :data:`PROXIMITY_WINDOW` characters after the name — and only one.

    Two ids in the window means the name sits in a list and we cannot say which is its own, so
    nothing is attributed. That refusal is the point: a coin flip here is a permanent wrong answer
    in the oracle.
    """
    name = raw_name.strip().strip("[]() ")
    if len(name) < 4:
        return None
    position = text.lower().find(name.lower())
    if position < 0:
        return None
    window = text[position + len(name): position + len(name) + PROXIMITY_WINDOW]
    # A following reference marker ends the window: past it we are reading someone else's entry.
    if following := _MARKER.search(window):
        window = window[: following.start()]
    refs = [r for r in extract(window) if r.kind in kinds]
    return refs[0] if len(refs) == 1 else None
