"""The premium novelty checker — a thin wrapper around ``novelty_rag/system/`` (retrieval +
claims + adjudicate + graph), the tunable half of the novelty-RAG benchmark.

**Never** ``novelty_rag/bench/``: that package is the frozen, import-isolated evaluator
(sha256-pinned, AST-checked to never import ``system``) and must stay that way — calling it
from production code would be exactly the kind of use the freeze exists to prevent. This
module only reaches ``system.run.run_paper``, the same function the benchmark loop calls when
it measures a policy change.

``novelty_rag.core.corpus.Paper`` is tied to the frozen 300-paper metadata/goldset corpus and
is not meant to be constructed for an arbitrary live paper. What ``system/`` actually touches
on a ``Paper`` is five attributes (``stem``, ``title``, ``markdown()``, ``abstract()``,
``body_text()`` — see that module's own docstring), so :class:`_AdHocPaper` duck-types exactly
that surface for a user-uploaded paper, without going anywhere near the goldset machinery.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from paperlib.clients import LLMVendor

from saas import usage

# Mirrors novelty_rag.core.corpus.Paper's abstract()/body_text() regex logic — generic text
# slicing, not corpus-specific, so duplicating two short regexes is cheaper and safer than
# constructing a corpus-bound Paper for text that was never part of that corpus.
_TAIL_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,4}\s*(?:[A-Z]|\d+)?[.\s]*"
    r"(references|bibliography|appendix|appendices|acknowledgements?|acknowledgments?)\b",
    re.IGNORECASE | re.MULTILINE,
)
_ABSTRACT_RE = re.compile(r"^\s{0,3}#{1,4}\s*(?:\d+[.\s]*)?abstract\b", re.IGNORECASE | re.MULTILINE)
_ANY_HEADING_RE = re.compile(r"^\s{0,3}#{1,4}\s+\S", re.MULTILINE)


@dataclass
class _AdHocPaper:
    stem: str
    title: str
    _markdown: str

    def markdown(self) -> str:
        return self._markdown

    def abstract(self) -> str:
        md = self._markdown
        m = _ABSTRACT_RE.search(md)
        if m is None:
            head = md[:4000]
            nxt = _ANY_HEADING_RE.search(head)
            return (head[: nxt.start()] if nxt else head).strip()
        rest = md[m.end():]
        nxt = _ANY_HEADING_RE.search(rest)
        return (rest[: nxt.start()] if nxt else rest).strip()

    def body_text(self) -> str:
        md = self._markdown
        m = _TAIL_HEADING_RE.search(md)
        return (md[: m.start()] if m else md).strip()


def run_novelty_check(
    paper_md: str,
    vendor: LLMVendor,
    *,
    stem: str,
    title: str | None = None,
    user_id: str | None = None,
    paper_id: str | None = None,
) -> dict:
    """Runs claims → retrieve → adjudicate → graph for one paper. Returns the graph plus the
    artifacts behind it (same shape ``novelty_rag.system.run.run_paper`` returns)."""
    from novelty_rag.core.llm import CallLedger
    from novelty_rag.core.search import SearchService
    from novelty_rag.system import policy as policy_mod
    from novelty_rag.system import run as run_mod

    paper = _AdHocPaper(stem=stem, title=title or stem, _markdown=paper_md)
    policy = policy_mod.load()
    call_ledger = CallLedger()

    start = time.monotonic()
    result = run_mod.run_paper(paper, policy, vendor=vendor, service=SearchService(), ledger=call_ledger)
    latency_ms = int((time.monotonic() - start) * 1000)

    usage.log_usage_event(
        feature="novelty", stage="run_paper", vendor=vendor.provider, model=vendor.model,
        tokens_in=call_ledger.input_tokens, tokens_out=call_ledger.output_tokens,
        latency_ms=latency_ms, user_id=user_id, paper_id=paper_id,
    )
    return result
