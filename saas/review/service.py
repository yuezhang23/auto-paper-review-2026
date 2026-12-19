"""Full paper review — wraps the review pipeline's Stage 9a (``generate_review``) rather than
the whole ``ReviewPipeline`` orchestrator, because the SaaS fast path needs a different shape
than the CLI batch tool: no related-work search (the single biggest latency risk — see
``saas/settings.py``'s stage timeouts), a long-paper compaction step the CLI pipeline doesn't
have, and per-stage Braintrust spans.

Infra problem #1 (long papers) and #2 (<5min) both live here:

* **Long paper.** Past :data:`LONG_PAPER_CHARS`, the raw markdown is replaced by the same
  compact rendering the 7-dimension scorer judges from — paper card + body (sections raw or
  stubbed) + the quote-grounded evidence ledger — built via
  :mod:`paperlib.scoring.context` and :mod:`paperlib.scoring.ledger`, the same map-reduce the
  scorer already pays for. One mechanism, two consumers.
* **<5 minutes.** No related-work search in the fast path (``summaries={}`` — the CLI
  pipeline's own ``--skip-related-work``), and every stage below is wrapped by the caller
  (``saas/review/tasks.py``'s arq job) in a watchdog timeout that degrades rather than blocks.
"""
from __future__ import annotations

import time
from typing import Any, Callable

from paperlib.clients import LLMVendor
from paperlib.scoring import context as ctx_mod
from paperlib.scoring import ledger as ledger_mod
from paperlib.sections import extract_sections
from saas.review.pipeline.modules.understanding.understanding import format_review_markdown, generate_review

from saas import usage

#: Past this many characters, compact the paper through the evidence ledger instead of sending
#: raw markdown — the same threshold logic as "does this paper fit comfortably in one call
#: alongside the review rubric and still leave headroom for a long generated answer".
LONG_PAPER_CHARS = 60_000

TEMPLATES: dict[str, dict[str, Any]] = {
    "iclr": {"venue": "ICLR", "brevity": None},
    "neurips": {"venue": "NeurIPS", "brevity": None},
    "short": {"venue": "ICLR", "brevity": "Keep every section to 2-3 sentences; this is a short-form review."},
}


def _compact_paper(
    paper_md: str, vendor: LLMVendor, on_stage: Callable[[str], None],
    *, user_id: str | None = None, paper_id: str | None = None,
) -> str:
    on_stage("parsing_sections")
    sections = extract_sections(paper_md)

    on_stage("building_ledger")
    start = time.monotonic()
    ledger = ledger_mod.build_ledger(paper_md, sections, vendor)
    latency_ms = int((time.monotonic() - start) * 1000)
    ledger_text = ledger_mod.format_ledger(ledger)
    # Its own UsageEvent, not folded into the final "generating_review" row below — this is
    # the intermediate stage breakdown the usage dashboard shows (the ledger build is usually
    # the dominant chunk of a compacted review's latency; collapsing it into one "generate"
    # total hid that). token counts are a char/4 estimate like every other LLM-call estimate in
    # this codebase (paperlib.scoring.ledger's own _extract_shard calls don't surface the
    # underlying API's real token usage — call_tool_json discards response.usage — so this
    # matches the existing convention rather than inventing a precise number it can't back up).
    usage.log_usage_event(
        feature="review", stage="building_ledger", vendor=vendor.provider, model=vendor.model,
        tokens_in=len(paper_md) // 4, tokens_out=len(ledger_text) // 4, latency_ms=latency_ms,
        user_id=user_id, paper_id=paper_id,
    )
    return "\n\n".join([
        ctx_mod.paper_card(sections),
        "=== PAPER (sections withheld below are stubbed; the ledger stands in for them) ===",
        ctx_mod.render_body(sections, ledger),
        "=== EVIDENCE LEDGER (verbatim, verified quotes) ===",
        ledger_text,
    ])


def _noop_stage(_stage: str) -> None:
    return None


def generate_full_review(
    paper_md: str,
    vendor: LLMVendor,
    *,
    template: str = "iclr",
    summaries: dict | None = None,
    user_id: str | None = None,
    paper_id: str | None = None,
    on_stage: Callable[[str], None] = _noop_stage,
) -> dict:
    """Returns ``{"structured": {...}, "markdown": "...", "compacted": bool}``.

    ``on_stage`` is called synchronously at each pipeline-stage transition — ``tasks.py`` binds
    it to ``jobs.publish_progress`` so the frontend's progress bar reflects where the job
    actually is (parsing, the evidence-ledger build, or the final generation call) rather than
    one blanket "generating" for the whole run. This runs inside ``asyncio.to_thread``, so
    ``on_stage`` must be a plain synchronous callable, never a coroutine.
    """
    cfg = TEMPLATES.get(template, TEMPLATES["iclr"])
    compacted = len(paper_md) > LONG_PAPER_CHARS
    review_input = (
        _compact_paper(paper_md, vendor, on_stage, user_id=user_id, paper_id=paper_id)
        if compacted else paper_md
    )

    on_stage("generating_review")
    start = time.monotonic()
    review_dict, review_md = generate_review(
        review_input, summaries or {}, vendor=vendor, venue=cfg["venue"], year=2026,
    )
    if cfg.get("brevity"):
        review_md = f"{review_md}\n\n_Template note: {cfg['brevity']}_"
    latency_ms = int((time.monotonic() - start) * 1000)

    usage.log_usage_event(
        feature="review", stage="generating_review", vendor=vendor.provider, model=vendor.model,
        tokens_in=len(review_input) // 4, tokens_out=len(review_md) // 4, latency_ms=latency_ms,
        user_id=user_id, paper_id=paper_id,
    )
    return {"structured": review_dict, "markdown": review_md, "compacted": compacted}


def revise_section(
    paper_md: str,
    vendor: LLMVendor,
    *,
    section_title: str,
    instruction: str,
) -> tuple[str, str]:
    """Rewrites one section in place, returning ``(new_markdown, diff_summary)``.

    A targeted LLM rewrite of the one flagged section, not a full pipeline rerun — this is
    what the chatbot's "revise partially" action means in practice: an author fixes exactly
    the thing a pre-submission flag named, without re-running OCR or related-work search.
    """
    sections = extract_sections(paper_md)
    target = next(
        (s for s in sections.get("sections", []) if s.get("title", "").strip().lower() == section_title.strip().lower()),
        None,
    )
    if target is None:
        raise ValueError(f"no section titled {section_title!r} found in the paper")

    system = (
        "You are revising ONE section of a research paper on the author's instruction. "
        "Return only the revised section, starting with the same heading line, in markdown. "
        "Do not touch any other section, and do not invent results or citations not already "
        "implied by the rest of the paper."
    )
    user = (
        f"Full paper, for context:\n\n{paper_md}\n\n"
        f"=== SECTION TO REVISE ===\n{target['raw']}\n\n"
        f"=== INSTRUCTION ===\n{instruction}"
    )
    response = vendor.chat(system=system, user=user, max_tokens=4096, tools=None, thinking=False)
    new_section = response.choices[0].message.content.strip()
    new_markdown = paper_md.replace(target["raw"], new_section, 1)
    diff_summary = f"Revised {section_title!r}: {instruction}"
    return new_markdown, diff_summary


__all__ = ["TEMPLATES", "LONG_PAPER_CHARS", "generate_full_review", "revise_section", "format_review_markdown"]
