"""
Find the prior works reviewers cited as weakening a rejected paper's novelty.

Scans ``metadata_300.json`` for papers with a ``decision`` of *Reject* and asks
a DeepSeek LLM (via the shared client infra) to read the reviews and extract the
specific PRIOR WORKS — named papers, baselines, models, methods, or frameworks —
that a reviewer pointed to when arguing the paper is not novel, is incremental,
or is too similar to existing work.

Per prior work the LLM returns its identifiable name and its arXiv id (when known),
so the output is a plain list of ``{arxiv_id, name}``.

Mirrors the structure of ``eval/review_scoring.py``: an OpenAI-compatible
structured tool call, a resumable/atomic JSON output, and a threaded batch.

Run:
    python -m saas.review.pipeline.eval.find_novelty_rejections
    python -m saas.review.pipeline.eval.find_novelty_rejections --limit 20 --vendor deepseek
"""
from __future__ import annotations

import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from saas.review.pipeline.infra.clients import get_tool_call, llm_chat, setup_analysis_client
from saas.review.pipeline.eval.review_scoring import _format_reviews

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent / "data" / "metadata_300.json"
_REVIEW_CHAR_LIMIT = 60_000  # keeps total context within the model window


# ─── Tool schema (prior works that weaken novelty) ────────────────────────────
PRIOR_WORK_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_prior_works",
        "description": (
            "Report the specific prior works (named papers, baselines, models, "
            "methods, or frameworks) that reviewers cited as weakening this "
            "paper's novelty."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prior_works": {
                    "type": "array",
                    "description": (
                        "One entry per distinct prior work a reviewer named when arguing the "
                        "paper is not novel, is incremental, or is too similar to existing "
                        "work. Empty if reviewers named no such prior work."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": (
                                    "The prior work's identifiable name: its paper title, its "
                                    "method/model/baseline name (e.g. 'PLUTO', 'Transformer-XL'), "
                                    "or 'Author et al. (year)'."
                                ),
                            },
                            "arxiv_id": {
                                "type": "string",
                                "description": (
                                    "arXiv id of that prior work if you can identify it "
                                    "(e.g. '2203.11305'); empty string if unknown."
                                ),
                            },
                        },
                        "required": ["name", "arxiv_id"],
                    },
                },
            },
            "required": ["prior_works"],
        },
    },
}

_SYSTEM_PREAMBLE = """\
You are an expert academic-review analyst. You will be shown the real peer
reviews submitted by ICLR reviewers for a single paper that was REJECTED.

Your task: extract the specific PRIOR WORKS that reviewers named as reasons the
paper lacks novelty — i.e. any paper, baseline, model, method, or framework a
reviewer points to when arguing the paper is not novel, is incremental, or is
too similar to / a minor variation of existing work.

Rules:
  * Include a prior work ONLY when a reviewer cites it in a novelty/similarity
    argument. Ignore works mentioned only as missing baselines, general
    background, or for non-novelty reasons.
  * Give each work's identifiable name (paper title, method/model/baseline name,
    or 'Author et al. (year)') and its arXiv id if you know it (else empty).
  * If no reviewer names such a prior work, return an empty list.

Call `submit_prior_works` with the list.
"""


# ─── Per-paper extraction ────────────────────────────────────────────────────
def extract_prior_works(
    official_values: list[dict],
    client: OpenAI | None,
    paper_title: str | None = None,
) -> list[dict]:
    """Extract the prior works reviewers named as weakening the paper's novelty.

    Returns a list of ``{"name", "arxiv_id"}`` (empty when none were named)."""
    reviews_text = _format_reviews(official_values)
    if not reviews_text:
        raise ValueError("No non-empty reviews in official_values.")
    if len(reviews_text) > _REVIEW_CHAR_LIMIT:
        logger.warning("Reviews truncated to %d chars.", _REVIEW_CHAR_LIMIT)
        reviews_text = reviews_text[:_REVIEW_CHAR_LIMIT]

    system_content = (
        _SYSTEM_PREAMBLE
        + (f"\n\nPaper title: {paper_title}" if paper_title else "")
        + "\n\nOfficial ICLR reviews:\n\n"
        + reviews_text
    )
    user_message = (
        "List the prior works reviewers named as weakening this paper's novelty "
        "and call `submit_prior_works`."
    )
    response = llm_chat(
        client,
        system=system_content,
        user=user_message,
        max_tokens=4096,
        tools=[PRIOR_WORK_TOOL],
        thinking=True,
    )
    tool_call = get_tool_call(response)
    return json.loads(tool_call.function.arguments).get("prior_works", [])


# ─── Batch driver ──────────────────────────────────────────────────────────────
def _is_reject(decision: str | None) -> bool:
    return bool(decision) and "reject" in decision.lower()


def _flush(out_path: Path, results: dict) -> None:
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp.replace(out_path)


def analyze_rejections(
    client: OpenAI | None,
    data_path: Path = _DATA_PATH,
    limit: int | None = None,
    out_path: Path | None = None,
    resume: bool = True,
    batch_size: int = 8,
) -> dict:
    """Extract novelty-weakening prior works from every rejected paper's reviews.

    Returns a dict keyed by pdf stem: {paper_id, paper_title, prior_works:[...]}.
    When ``out_path`` is set the file is atomically rewritten after each paper
    (durable, resumable).
    """
    meta = json.loads(data_path.read_text(encoding="utf-8"))
    rejects = [e for e in meta if _is_reject(e.get("decision"))]
    if limit is not None:
        rejects = rejects[:limit]
    logger.info("%d rejected papers found (of %d total).", len(rejects), len(meta))

    results: dict = {}
    if out_path is not None and resume and out_path.exists():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
            logger.info("Resuming: %d papers already done.", len(results))
        except json.JSONDecodeError:
            logger.warning("Could not parse %s; starting fresh.", out_path)

    pending: list[tuple[str, dict]] = []
    for entry in rejects:
        stem = Path(entry["pdf_name"]).stem
        if stem in results:
            continue
        reviews = entry.get("official_values") or []
        if not any(isinstance(r, dict) and r for r in reviews):
            logger.warning("Skipping %s: no official reviews.", stem)
            continue
        pending.append((stem, entry))

    if not pending:
        return results

    lock = threading.Lock()

    def _worker(stem: str, entry: dict):
        prior_works = extract_prior_works(
            entry["official_values"], client, paper_title=entry.get("paper_title")
        )
        return stem, {
            "paper_id": entry.get("paper_id"),
            "paper_title": entry.get("paper_title"),
            "prior_works": prior_works,
        }

    with ThreadPoolExecutor(max_workers=max(1, batch_size)) as pool:
        futures = {pool.submit(_worker, stem, entry): stem for stem, entry in pending}
        pbar = tqdm(as_completed(futures), total=len(futures),
                    desc=f"Judging rejects (batch={batch_size})", unit="paper")
        for fut in pbar:
            stem = futures[fut]
            pbar.set_postfix_str(stem)
            try:
                _, record = fut.result()
            except Exception as exc:
                logger.error("Judgement failed for %s: %s", stem, exc)
                continue
            with lock:
                results[stem] = record
                if out_path is not None:
                    _flush(out_path, results)

    return results


def _collect_prior_works(results: dict) -> list[dict]:
    """Flatten every paper's prior works into one deduped list of {arxiv_id, name}."""
    seen: set[tuple[str, str]] = set()
    prior_works: list[dict] = []
    for rec in results.values():
        for pw in rec.get("prior_works", []):
            name = (pw.get("name") or "").strip()
            arxiv_id = (pw.get("arxiv_id") or "").strip()
            if not name and not arxiv_id:
                continue
            key = (arxiv_id, name.lower())
            if key in seen:
                continue
            seen.add(key)
            prior_works.append({"arxiv_id": arxiv_id, "name": name})
    prior_works.sort(key=lambda w: (w["name"].lower(), w["arxiv_id"]))
    return prior_works


def _print_summary(prior_works: list[dict]) -> None:
    """Print the flat list of novelty-weakening prior works."""
    print(f"\n{'='*70}")
    print(f"{len(prior_works)} distinct prior work(s) cited by reviewers as "
          f"weakening novelty.")
    print("=" * 70)
    for pw in prior_works:
        print(f"  {pw['arxiv_id'] or '(no arxiv id)':<16}  {pw['name']}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract the prior works reviewers cited as weakening a "
                    "rejected paper's novelty."
    )
    parser.add_argument("--input", type=Path, default=_DATA_PATH,
                        help="Review-metadata JSON (default: data/metadata_300.json).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of rejected papers to process.")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Concurrent LLM requests.")
    parser.add_argument("--output_dir", type=Path,
                        default=Path(__file__).parent / "out",
                        help="Directory for output JSON.")
    parser.add_argument("--vendor", type=str, default="deepseek",
                        help="LLM vendor: deepseek (default), gpt/openai, anthropic/claude.")
    parser.add_argument("--api", type=str, default=None,
                        help="LLM API key (overrides environment variable).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "novelty_rejections.json"
    prior_works_path = args.output_dir / "novelty_prior_works.json"

    try:
        client, kind = setup_analysis_client(vendor=args.vendor, api_key=args.api)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
    if kind == "anthropic":
        # review_scoring reuses the OpenAI-compatible client path; the anthropic
        # native path isn't wired here, so require an OpenAI-compatible vendor.
        raise SystemExit(
            "The anthropic vendor is not supported by this script; use --vendor deepseek."
        )

    results = analyze_rejections(
        client,
        data_path=args.input,
        limit=args.limit,
        out_path=out_path,
        batch_size=args.batch_size,
    )
    prior_works = _collect_prior_works(results)
    _print_summary(prior_works)
    prior_works_path.write_text(json.dumps(prior_works, indent=2), encoding="utf-8")
    print(f"\nWrote {len(results)} per-paper records to {out_path}")
    print(f"Wrote {len(prior_works)} prior works to {prior_works_path}")
