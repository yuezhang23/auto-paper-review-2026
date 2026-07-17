"""
Find rejected papers whose reviewers argued the work lacks novelty.

Scans ``metadata_300.json`` for papers with a ``decision`` of *Reject* and asks
a DeepSeek LLM (via the shared client infra) to judge, per paper, whether at
least one reviewer explicitly argued that the paper

  * lacks novelty / is not novel / is incremental, OR
  * is too similar to / a minor variation of an existing method, framework,
    architecture, or prior paper.

For each flagged paper the LLM returns the supporting verbatim quote(s) and
which reviewer raised the concern, so results are auditable.

Mirrors the structure of ``eval/review_scoring.py``: an OpenAI-compatible
structured tool call, a resumable/atomic JSON output, and a threaded batch.

Run:
    python -m review_pipeline.eval.find_novelty_rejections
    python -m review_pipeline.eval.find_novelty_rejections --limit 20 --vendor deepseek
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

from review_pipeline.infra.clients import get_tool_call, llm_chat, setup_analysis_client
from review_pipeline.eval.review_scoring import _format_reviews

logger = logging.getLogger(__name__)

_DATA_PATH = Path(__file__).parent.parent / "data" / "metadata_300.json"
_REVIEW_CHAR_LIMIT = 60_000  # keeps total context within the model window


# ─── Tool schema (structured verdict) ─────────────────────────────────────────
NOVELTY_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_novelty_verdict",
        "description": (
            "Report whether any reviewer of this paper argued that it lacks "
            "novelty or is too similar to existing methods/frameworks/prior work."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "novelty_concern": {
                    "type": "boolean",
                    "description": (
                        "True if AT LEAST ONE reviewer explicitly argued the paper "
                        "lacks novelty, is incremental, or is too similar to an "
                        "existing method/framework/architecture/prior paper. "
                        "False if no reviewer made such an argument (generic "
                        "weaknesses about experiments, writing, or scope do NOT count)."
                    ),
                },
                "evidence": {
                    "type": "array",
                    "description": (
                        "One entry per reviewer who raised a novelty/similarity "
                        "concern. Empty when novelty_concern is false."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "review_id": {
                                "type": "string",
                                "description": "review_id of the reviewer who raised it.",
                            },
                            "quote": {
                                "type": "string",
                                "description": (
                                    "Verbatim sentence(s) from that review that make "
                                    "the novelty/similarity argument."
                                ),
                            },
                            "concern_type": {
                                "type": "string",
                                "enum": ["lack_of_novelty", "similar_to_existing", "both"],
                                "description": "Which flavor of concern the quote expresses.",
                            },
                            "explanation": {
                                "type": "string",
                                "description": "1-2 sentence paraphrase of the reviewer's argument.",
                            },
                        },
                        "required": ["review_id", "quote", "concern_type", "explanation"],
                    },
                },
                "summary": {
                    "type": "string",
                    "description": "One sentence overall summary of the novelty verdict for this paper.",
                },
            },
            "required": ["novelty_concern", "evidence", "summary"],
        },
    },
}

_SYSTEM_PREAMBLE = """\
You are an expert academic-review analyst. You will be shown the *real* peer
reviews submitted by ICLR reviewers for a single paper that was REJECTED.

Your only task: decide whether AT LEAST ONE reviewer explicitly argued that the
paper is deficient in NOVELTY. This means an argument that the paper:
  * lacks novelty / is not novel / is incremental / offers marginal
    contribution, OR
  * is too similar to, a minor variation of, or a straightforward extension of
    an existing method, framework, architecture, objective, or specific prior
    paper.

Be strict and evidence-grounded:
  * A concern counts ONLY when the reviewer is arguing about originality /
    similarity-to-prior-work. Complaints purely about experiments, clarity,
    writing, missing baselines, theory gaps, or scope do NOT count on their own.
  * Quote the reviewer VERBATIM — do not paraphrase inside the `quote` field.
  * If no reviewer makes such an argument, set novelty_concern=false and return
    an empty evidence array.

Call `submit_novelty_verdict` with your verdict.
"""


# ─── Per-paper verdict ─────────────────────────────────────────────────────────
def judge_paper(
    official_values: list[dict],
    client: OpenAI | None,
    paper_title: str | None = None,
) -> dict:
    """Ask the LLM whether any reviewer argued the paper lacks novelty."""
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
        "Decide the novelty verdict for this paper and call "
        "`submit_novelty_verdict`. Quote reviewers verbatim."
    )
    response = llm_chat(
        client,
        system=system_content,
        user=user_message,
        max_tokens=4096,
        tools=[NOVELTY_TOOL],
        thinking=True,
    )
    tool_call = get_tool_call(response)
    return json.loads(tool_call.function.arguments)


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
    """Run the novelty judgement over every rejected paper.

    Returns a dict keyed by pdf stem: {paper_id, paper_title, decision,
    average_rating, verdict{...}}. When ``out_path`` is set the file is
    atomically rewritten after each paper (durable, resumable).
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
        verdict = judge_paper(
            entry["official_values"], client, paper_title=entry.get("paper_title")
        )
        return stem, {
            "paper_id": entry.get("paper_id"),
            "paper_title": entry.get("paper_title"),
            "decision": entry.get("decision"),
            "average_rating": entry.get("average_rating"),
            "verdict": verdict,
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


def _print_summary(results: dict) -> list[dict]:
    """Print the flagged papers and return them (novelty_concern=True)."""
    flagged = [
        {"stem": stem, **rec}
        for stem, rec in results.items()
        if rec.get("verdict", {}).get("novelty_concern")
    ]
    flagged.sort(key=lambda r: r.get("average_rating") or 0)
    print(f"\n{'='*70}")
    print(f"{len(flagged)} of {len(results)} rejected papers flagged for a "
          f"novelty / similarity-to-existing-work argument.")
    print("=" * 70)
    for rec in flagged:
        v = rec["verdict"]
        n = len(v.get("evidence", []))
        print(f"\n• {rec['paper_title']}  "
              f"(id={rec['paper_id']}, avg={rec['average_rating']}, "
              f"{n} reviewer(s))")
        print(f"    {v.get('summary', '')}")
        for ev in v.get("evidence", []):
            print(f"    - [{ev.get('concern_type')}] \"{ev.get('quote', '').strip()}\"")
    return flagged


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Find rejected papers whose reviewers argued lack of novelty."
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
    flagged_path = args.output_dir / "novelty_rejections_flagged.json"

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
    flagged = _print_summary(results)
    flagged_path.write_text(json.dumps(flagged, indent=2), encoding="utf-8")
    print(f"\nWrote {len(results)} verdicts to {out_path}")
    print(f"Wrote {len(flagged)} flagged papers to {flagged_path}")
