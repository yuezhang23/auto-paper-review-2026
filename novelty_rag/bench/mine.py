"""Stage 1 of the oracle: what did the reviewers actually argue about novelty?

One LLM call per paper over ``official_values``. The model returns arguments and the referents
each names; **everything else is derived here**, which is the whole reason this stage can be
trusted as ground truth:

- **Ids** (``A01``, ``G01``) are assigned in list order by our code. A model asked to mint ids
  produces duplicates, skips numbers, and cross-references ids it never defined — and then a
  validator cannot distinguish a real cross-reference from a hallucinated one.
- **Roles** come from :func:`novelty_rag.bench.schemas.role_for`, never from model output. The
  model is asked what *kind of thing* a referent is; it is never asked whether that thing should
  count toward recall.
- **Quote verification** is character-for-character against the text that reviewer actually
  wrote, using the same ``textmatch`` primitive the rest of the repo verifies claims with. An
  argument whose quote does not verify is kept and reported but excluded from the label set: the
  oracle is *what reviewers said*, and a paraphrase is what the miner said.
- **Attribution** is checked against the paper's real ``review_id`` set. Attributing an argument
  to a reviewer who did not write it is the miner's most common error and is invisible without
  the lookup — the quote then verifies against the wrong person or fails for the right reason by
  accident.

Every drop is counted into ``validation`` rather than swallowed, because a miner that silently
discarded half its output would look identical to one that found half as much.
"""
from __future__ import annotations

from typing import Any, Sequence

from novelty_rag import PROMPT_VERSIONS
from novelty_rag.bench import MINE_VERSION
from novelty_rag.bench.schemas import (
    CONCERN_TYPES, MINE_TOOL, POLARITIES, REFERENT_TYPES, role_for,
)
from novelty_rag.core import urls
from novelty_rag.core.corpus import Paper, Reviewer
from novelty_rag.core.ids import normalize_arxiv
from novelty_rag.core.llm import CallLedger, call_tool_json

SYSTEM = """\
You are reading the peer reviews of one paper submitted to ICLR.

Your job is to record every place a reviewer argued about the paper's NOVELTY, ORIGINALITY, or
the SIGNIFICANCE OF ITS IDEAS relative to prior work — in either direction. Praise counts as
much as objection.

Rules that matter more than completeness:

1. QUOTE VERBATIM. Every quote is checked character-for-character against what that reviewer
   wrote. Copy the span exactly; do not fix typos, expand abbreviations, or join distant
   sentences with an ellipsis.
2. ATTRIBUTE CORRECTLY. Use the review_id printed above the text you are quoting from.
3. DO NOT INVENT. Many papers are never faulted on novelty. An empty `arguments` list is a
   correct and common answer, and padding it corrupts the control group this benchmark depends
   on.
4. NAME ONLY WHAT THE REVIEWER NAMED. `raw_name` is the reviewer's own wording — "FineFilter",
   "Zhu et al. (2025)", "[1]" expanded to its reference-list entry if the reviewer supplied one.
   Never supply an arXiv id the reviewer did not write, and never complete a name from memory.
5. TYPE HONESTLY. A reviewer saying "only evaluated on BEIR" named a benchmark, not a prior
   paper. Getting this wrong puts something in the scoring denominator that no retriever could
   ever find.

A "novelty argument" is a claim about whether the paper's ideas are new or already known. A
request for a missing baseline counts (`missing_comparison`). A complaint about weak experiments,
unclear writing or a wrong proof does not.
"""

USER_TEMPLATE = """\
Paper title: {title}

The reviews follow. Each is preceded by its review_id — use those exact strings.

{reviews}
"""

#: Enough room for a committee of 8 with long weakness sections. Above this the tail is dropped
#: rather than the head: reviewers put their reference lists last, and the argument that cites
#: them is what we are here for, so the truncation is recorded and reported per paper.
REVIEW_CHAR_LIMIT = 60_000


def format_reviews(reviewers: Sequence[Reviewer]) -> tuple[str, bool]:
    """Render the committee for the prompt. Returns ``(text, truncated)``.

    Deliberately not ``review_scoring._format_reviews``: that one renders ratings for a scoring
    judge, and a rating in view here would let the miner infer the polarity it is supposed to
    read out of the prose. It prints the review_id, the label, and the four text fields — nothing
    numeric.
    """
    blocks: list[str] = []
    for r in reviewers:
        body = r.all_fields_text()
        if not body.strip():
            continue
        blocks.append(f"=== {r.label} (review_id={r.review_id}) ===\n{body}")
    text = "\n\n".join(blocks)
    if len(text) <= REVIEW_CHAR_LIMIT:
        return text, False
    return text[:REVIEW_CHAR_LIMIT], True


def _verify_quote(quote: str, reviewer: Reviewer | None) -> tuple[bool, tuple[int, int] | None]:
    """Locate a quote in the reviewer's own text, tolerating presentational drift.

    ``textmatch.locate`` is the repo's shared primitive — it normalizes whitespace and OCR
    hyphenation but not wording, so a paraphrase still fails while a reflowed line still passes.
    Imported lazily: ``review_pipeline.infra.config`` loads a tokenizer at import time and this
    module must stay free to import.
    """
    from review_pipeline.modules.shared import textmatch

    if reviewer is None or not (quote or "").strip():
        return False, None
    ok, start, end = textmatch.locate(quote, reviewer.all_fields_text())
    return bool(ok), ((start, end) if ok and start is not None else None)


def _clean_referent(raw: dict, group_seen: dict[int, int],
                    reviewer_text: str = "") -> dict | None:
    """One referent, typed, normalized, and given the identifier its reviewer linked.

    The link is found by regex over the reviewer's literal text, not asked of the model. The
    model *is* asked for ``arxiv_id_hint`` and it half-works — on paper 585 it recovered 8 of the
    12 URLs its committee wrote — but "the arXiv id ONLY if the reviewer wrote one" is ambiguous
    when what the reviewer wrote is ``https://arxiv.org/pdf/2404.06209``, and the package's own
    rule is that ids come from our code. So the regex wins where the two disagree, and the
    disagreement is recorded rather than resolved silently.
    """
    name = str(raw.get("raw_name") or "").strip()
    if not name:
        return None
    rtype = str(raw.get("referent_type") or "").strip()
    invented = rtype not in REFERENT_TYPES
    group = raw.get("composition_group")
    group = int(group) if isinstance(group, (int, float)) and not isinstance(group, bool) else None
    if group is not None:
        group_seen[group] = group_seen.get(group, 0) + 1

    model_hint = normalize_arxiv(str(raw.get("arxiv_id_hint") or "").strip())
    ref, how = urls.attribute(name, reviewer_text)

    external_ref = ref.to_dict() if ref is not None else None
    arxiv_hint = model_hint
    conflict = ""
    if ref is not None and ref.kind == "arxiv":
        if model_hint and model_hint != ref.value:
            conflict = f"model said {model_hint}, the reviewer's link says {ref.value}"
        arxiv_hint = ref.value

    return {
        "raw_name": name,
        "referent_type": rtype,
        # role_for() degrades an invented type to context_only rather than raising: one model
        # inventing a seventh type should cost one unscored referent, not a crashed 300-paper run.
        "role": role_for(rtype),
        "invented_type": invented,
        "arxiv_id_hint": arxiv_hint,
        "external_ref": external_ref,
        # ``in_name`` > ``reference_marker`` > ``proximity`` > ``model`` > ``none``. Kept so the
        # audit can show how confident the identity is, and so a bad attribution tier can be
        # switched off later without re-mining.
        "id_source": how if ref is not None else ("model" if model_hint else "none"),
        "id_conflict": conflict,
        "composition_group": group,
    }


def normalize(payload: dict, paper: Paper) -> dict:
    """Turn raw model output into numbered, verified, attributed records.

    This is the whole trust boundary of the mining stage and it is pure — no network, no model —
    so its behaviour on adversarial output is testable offline.
    """
    known_ids = paper.review_ids()
    by_id = {r.review_id: r for r in paper.reviewers}

    arguments: list[dict] = []
    targets: list[dict] = []
    seen_targets: dict[str, str] = {}          # normalized raw_name -> target_id
    group_seen: dict[int, int] = {}
    dropped = {"bad_review_id": 0, "empty_quote": 0, "bad_polarity": 0, "bad_concern_type": 0,
               "invented_referent_type": 0, "no_name": 0}

    for raw in payload.get("arguments") or []:
        if not isinstance(raw, dict):
            continue
        review_id = str(raw.get("review_id") or "").strip()
        quote = str(raw.get("quote") or "").strip()
        polarity = str(raw.get("polarity") or "").strip()
        concern = str(raw.get("concern_type") or "").strip()

        if review_id not in known_ids:
            dropped["bad_review_id"] += 1
            continue
        if not quote:
            dropped["empty_quote"] += 1
            continue
        if polarity not in POLARITIES:
            dropped["bad_polarity"] += 1
            continue
        if concern not in CONCERN_TYPES:
            # Recorded and kept: the concern vocabulary shapes reporting, not the label set, and
            # discarding a verified quote over a taxonomy slip loses real evidence.
            dropped["bad_concern_type"] += 1
            concern = "lack_of_novelty" if polarity == "objection" else "novelty_praised"

        reviewer = by_id.get(review_id)
        verified, offsets = _verify_quote(quote, reviewer)

        argument_id = f"A{len(arguments) + 1:02d}"
        target_ids: list[str] = []
        for raw_ref in raw.get("referents") or []:
            if not isinstance(raw_ref, dict):
                continue
            ref = _clean_referent(raw_ref, group_seen,
                                  reviewer.all_fields_text() if reviewer else "")
            if ref is None:
                dropped["no_name"] += 1
                continue
            if ref["invented_type"]:
                dropped["invented_referent_type"] += 1
            # One work named by three reviewers is one target with three source arguments, not
            # three targets. Without this the recall denominator counts popular objections twice.
            dedupe_key = _name_key(ref["raw_name"])
            if (existing := seen_targets.get(dedupe_key)) is not None:
                target_ids.append(existing)
                slot = next(t for t in targets if t["target_id"] == existing)
                slot["source_arguments"].append(argument_id)
                # One work named by three reviewers may be linked by only one of them. Take the
                # first identifier any of them supplied rather than only the first reviewer's.
                if not slot["arxiv_id_hint"] and ref["arxiv_id_hint"]:
                    slot["arxiv_id_hint"] = ref["arxiv_id_hint"]
                    slot["id_source"] = ref["id_source"]
                if not slot.get("external_ref") and ref.get("external_ref"):
                    slot["external_ref"] = ref["external_ref"]
                    slot["id_source"] = ref["id_source"]
                continue
            target_id = f"G{len(targets) + 1:02d}"
            seen_targets[dedupe_key] = target_id
            targets.append({
                "target_id": target_id,
                **{k: v for k, v in ref.items() if k != "invented_type"},
                "source_arguments": [argument_id],
            })
            target_ids.append(target_id)

        arguments.append({
            "argument_id": argument_id,
            "review_id": review_id,
            "reviewer_label": reviewer.label if reviewer else "",
            "polarity": polarity,
            "concern_type": concern,
            "quote": quote,
            "quote_verified": verified,
            "quote_offsets": list(offsets) if offsets else None,
            "explanation": str(raw.get("explanation") or "").strip(),
            "target_ids": target_ids,
        })

    n_quotes = len(arguments)
    n_verified = sum(1 for a in arguments if a["quote_verified"])
    return {
        "stem": paper.stem,
        "title": paper.title,
        "arguments": arguments,
        "targets": targets,
        "summary": str(payload.get("summary") or "").strip(),
        "validation": {
            "dropped": dropped,
            "n_arguments": n_quotes,
            "n_targets": len(targets),
            "quote_verified_rate": (n_verified / n_quotes) if n_quotes else None,
            # A composition group with one member is "just X plus Y" missing its Y. Conjunctive
            # scoring would then silently become single-target scoring, so it is surfaced.
            "singleton_composition_groups": sorted(g for g, n in group_seen.items() if n < 2),
            "id_sources": _id_sources(targets),
            "id_conflicts": [t["raw_name"] for t in targets if t.get("id_conflict")],
        },
        "mine_version": MINE_VERSION,
        "prompt_version": PROMPT_VERSIONS["mine"],
    }


def _name_key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _id_sources(targets) -> dict:
    """How each target got its identifier. A drop in the strong tiers is a regression signal."""
    counts: dict[str, int] = {}
    for target in targets:
        counts[target.get("id_source", "none")] = counts.get(target.get("id_source", "none"), 0) + 1
    return dict(sorted(counts.items()))


def mine_paper(paper: Paper, vendor: Any, *, ledger: CallLedger | None = None) -> dict:
    """Mine one paper's committee. One LLM call; raises only if it never parses."""
    reviews, truncated = format_reviews(paper.reviewers)
    if not reviews.strip():
        # A paper whose reviews are all empty is a real corpus state, not an error. It mines to
        # zero arguments and is later dropped for having no resolvable target.
        record = normalize({"arguments": [], "summary": ""}, paper)
        record["validation"]["no_reviews"] = True
        return record

    payload = call_tool_json(
        vendor,
        MINE_TOOL,
        SYSTEM,
        USER_TEMPLATE.format(title=paper.title, reviews=reviews),
        stage="mine",
        max_tokens=8192,
        label=f"mine[{paper.stem}]",
        ledger=ledger,
    )
    record = normalize(payload, paper)
    record["validation"]["reviews_truncated"] = truncated
    return record
