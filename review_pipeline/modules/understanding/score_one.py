"""Score one paper, on either backend, on any subset of dimensions.

    # one call, all 7 dimensions, each citing the evidence ledger (the default)
    python -m review_pipeline.modules.understanding.score_one \
        review_pipeline/data/samples/585.md --vendor kimi

    # one agent per dimension, in parallel, configured from .claude/scoring-agents/
    python -m review_pipeline.modules.understanding.score_one \
        review_pipeline/data/samples/585.md --vendor kimi --backend agents

    # iterate on a single dimension's rubric — one agent, not seven
    python -m review_pipeline.modules.understanding.score_one \
        review_pipeline/data/samples/585.md --vendor kimi --backend agents \
        --dimensions originality

    # an ablation arm, and what it would cost, without spending anything
    python -m review_pipeline.modules.understanding.score_one \
        review_pipeline/data/samples/585.md --backend agents \
        --agent-variant fullraw --dry-run

Deliberately standalone: it drives Module 2's splitter and the scoring backends directly,
without the pipeline's cache, so a vendor or backend comparison cannot accidentally read
another configuration's cached scores. (``dimension_scores`` is a *shared* cache stage under
``ArmStageCache`` — a second arm scoring the same paper would otherwise load the first arm's
answer and emit it verbatim.)

Pass A (the evidence ledger) always runs on ``--vendor``. On the ``agents`` backend the
dimension agents themselves run on the Claude Agent SDK against ``SCORE_AGENT_VENDOR``, or
``--agent-vendor``; the two are separate knobs because the ledger is a cheap extraction job and
the agents are not.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from review_pipeline.infra import clients
from review_pipeline.infra.tools import DIMENSIONS
from review_pipeline.modules.sections.sections import extract_sections
from review_pipeline.modules.shared.utils import load_cached_summaries
from review_pipeline.modules.understanding import agent_defs, agent_scorer, scorer


def _build_vendor(name: str):
    vendor_key = clients.resolve_vendor(name)
    preset = clients._VENDOR_PRESETS[vendor_key]
    api_key = clients.vendor_key(preset)
    if not api_key:
        raise SystemExit(f"vendor {vendor_key!r} has no key — set {preset['env_var']}")
    return vendor_key, clients.LLMVendor(
        provider=preset["provider"], model=preset["model"], base_url=preset["base_url"],
        api_key=api_key,
        thinking="auto",
        max_tokens=int(clients._num(preset.get("max_tokens"), 0)),
        timeout=clients._num(preset.get("timeout"), 0),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("markdown", type=Path)
    p.add_argument("--vendor", default="deepseek",
                   help="Vendor for Pass A / the grounded backend: deepseek | kimi | qwen | gpt")
    p.add_argument("--backend", choices=scorer.BACKENDS, default=None,
                   help=f"Scoring backend (default: {scorer.DEFAULT_BACKEND}, or $SCORE_BACKEND)")
    p.add_argument("--dimensions", default=None, metavar="D1,D2",
                   help="Comma-separated subset to score (default: all 7)")
    p.add_argument("--agent-variant", default="default", metavar="NAME",
                   help="With --backend agents: an ablation arm from "
                        ".claude/scoring-agents/variants.yaml")
    p.add_argument("--agent-vendor", default=None,
                   help="With --backend agents: vendor behind the agents (default $SCORE_AGENT_VENDOR)")
    p.add_argument("--summaries", type=Path, default=None, metavar="PATH",
                   help="Related-work summaries JSON. Default: scavenge a cached "
                        "step_outputs/<stem>/summaries.json.")
    p.add_argument("--no-related-work", action="store_true",
                   help="Score with no related work at all, even if a cache has some. This is "
                        "the honest way to reproduce the old hard-coded behaviour.")
    p.add_argument("--ledger", type=Path, default=None,
                   help="Reuse a ledger JSON from a previous run instead of rebuilding Pass A")
    p.add_argument("--out", type=Path, default=Path("out/scores"))
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would run — contexts, sizes, section dispositions — and exit. "
                        "0 API calls.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(message)s")

    backend = scorer.resolve_backend(args.backend)
    try:
        dims = scorer.resolve_dimensions(
            args.dimensions.replace(" ", "").split(",") if args.dimensions else None
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    md = args.markdown.read_text(encoding="utf-8", errors="replace")
    sections = extract_sections(md)
    stem = args.markdown.stem

    # ── dry run: everything that costs nothing ────────────────────────────────
    if args.dry_run:
        problems = agent_defs.validate(variant=args.agent_variant) if backend == "agents" else []
        if problems:
            print(f"{len(problems)} control-plane problem(s):", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print(f"[dry-run] {stem}: {len(sections['sections'])} sections, {len(md):,} chars")
        print(f"[dry-run] backend={backend} dimensions={','.join(dims)}")
        if backend == "agents":
            plan = agent_scorer.describe_plan(sections, dims, variant=args.agent_variant)
            print(f"[dry-run] variant={plan['variant']} "
                  f"agents on {plan['agent_vendor']}/{plan['agent_model']}, "
                  f"ledger={'yes' if plan['needs_ledger'] else 'no'}")
            for dim, info in plan["agents"].items():
                d = info["disposition"]
                print(f"    {dim:44} body={info['body_chars']:>8,}  "
                      f"raw={d['n_raw']:>2} stub={d['n_stub']:>2} omit={d['n_omit']:>2}  "
                      f"web={'yes' if info['tools'] else 'no'}")
            print(f"[dry-run] total body {plan['total_body_chars']:,} chars over "
                  f"{plan['paper_chars']:,} of paper = "
                  f"{plan['context_duplication_ratio']}x duplication")
        else:
            print("[dry-run] one shared context for every dimension (~1.0x duplication); "
                  "run without --dry-run to build the ledger and score.")
        return 0

    vendor_key, vendor = _build_vendor(args.vendor)
    ledger = json.loads(args.ledger.read_text(encoding="utf-8")) if args.ledger else None

    # Related-work summaries used to be hard-coded to ``{}`` here, which quietly made the
    # ``related_work`` context flag — and therefore the ``norelated`` ablation — a no-op on this
    # entry point. Load whatever a Module 4 run left on disk; say so either way, because an
    # empty dict is how that went unnoticed for so long.
    summaries = ({} if args.no_related_work
                 else (json.loads(args.summaries.read_text(encoding="utf-8"))
                       if args.summaries else load_cached_summaries(stem)))
    print(f"[{vendor_key}] {stem}: {len(sections['sections'])} sections, {len(md):,} chars "
          f"→ backend={backend}, {len(dims)} dimension(s), {vendor.describe()}")
    print(f"  related work: {len(summaries)} cached summary/summaries"
          f"{' (none found — the two prior-art agents will see no related work)' if not summaries else ''}")

    started = time.monotonic()
    scores, judgments, ledger, run_info = scorer.score_paper_detailed(
        sections, summaries, vendor,
        paper_md=md, ledger=ledger, dimensions=dims,
        backend=backend, variant=args.agent_variant, agent_vendor=args.agent_vendor,
    )
    elapsed = time.monotonic() - started

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = backend if backend == scorer.DEFAULT_BACKEND else f"{backend}-{args.agent_variant}"
    payload = {
        "paper_id": stem,
        "vendor": vendor_key,
        "model": vendor.model,
        "backend": backend,
        "dimensions": dims,
        "seconds": round(elapsed, 1),
        "scores": scores,
        "judgments": judgments,
        "run_info": run_info,
        "ledger_stats": ledger.get("stats", {}),
    }
    path = out_dir / f"{stem}.{vendor_key}.{tag}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{stem}.{vendor_key}.ledger.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    grounded = sum(1 for j in judgments.values() if j["grounded"])
    stats = ledger.get("stats", {})
    print(f"[{vendor_key}] {elapsed:.0f}s · {stats.get('n_records', 0)} ledger records · "
          f"{stats.get('quote_verified_rate')} verified · {grounded}/{len(dims)} grounded · "
          f"{run_info.get('context_duplication_ratio')}x duplication")
    for dim in DIMENSIONS:
        if dim not in scores:
            continue
        cites = ", ".join(judgments[dim]["resolved_ids"][:4]) or "no citations"
        flag = "  (DEFAULTED)" if judgments[dim].get("defaulted") else ""
        print(f"    {dim:44} {scores[dim]['score']:>2}/10  [{cites}]{flag}")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
