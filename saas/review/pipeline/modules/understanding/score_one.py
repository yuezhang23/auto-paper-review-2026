"""Score one paper on one vendor, writing the scores, the audit trail and the ledger.

    python -m saas.review.pipeline.modules.understanding.score_one \
        saas/review/pipeline/data/samples/585.md --vendor kimi --out out/scores

Deliberately standalone: it drives Module 2's splitter and the two scoring passes directly,
without the pipeline's cache, so a vendor comparison cannot accidentally read another
vendor's cached scores. (``dimension_scores`` is a *shared* cache stage under
``ArmStageCache`` — a second arm scoring the same paper would otherwise load the first
arm's answer and emit it verbatim.)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from saas.review.pipeline.infra import clients
from saas.review.pipeline.infra.tools import DIMENSIONS
from saas.review.pipeline.modules.sections.sections import extract_sections
from saas.review.pipeline.modules.understanding import scorer_grounded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("markdown", type=Path)
    parser.add_argument("--vendor", required=True, help="deepseek | kimi | qwen | gpt")
    parser.add_argument("--out", type=Path, default=Path("out/scores"))
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(message)s")

    vendor_key = clients.resolve_vendor(args.vendor)
    preset = clients._VENDOR_PRESETS[vendor_key]
    api_key = clients.vendor_key(preset)
    if not api_key:
        print(f"vendor {vendor_key!r} has no key — set {preset['env_var']}", file=sys.stderr)
        return 1
    vendor = clients.LLMVendor(
        provider=preset["provider"], model=preset["model"], base_url=preset["base_url"],
        api_key=api_key,
        thinking="auto",
        max_tokens=int(clients._num(preset.get("max_tokens"), 0)),
        timeout=clients._num(preset.get("timeout"), 0),
    )

    md = args.markdown.read_text(encoding="utf-8", errors="replace")
    sections = extract_sections(md)
    stem = args.markdown.stem
    print(f"[{vendor_key}] {stem}: {len(sections['sections'])} sections, {len(md):,} chars "
          f"→ {vendor.describe()}")

    started = time.monotonic()
    scores, judgments, ledger = scorer_grounded.score_paper_grounded(
        sections, {}, vendor, paper_md=md)
    elapsed = time.monotonic() - started

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "paper_id": stem,
        "vendor": vendor_key,
        "model": vendor.model,
        "seconds": round(elapsed, 1),
        "scores": scores,
        "judgments": judgments,
        "ledger_stats": ledger["stats"],
        "context_chars": len(scorer_grounded.build_context(sections, ledger, {})),
    }
    path = out_dir / f"{stem}.{vendor_key}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{stem}.{vendor_key}.ledger.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    grounded = sum(1 for j in judgments.values() if j["grounded"])
    print(f"[{vendor_key}] {elapsed:.0f}s · {ledger['stats']['n_records']} ledger records · "
          f"{ledger['stats']['quote_verified_rate']} verified · {grounded}/7 grounded")
    for dim in DIMENSIONS:
        print(f"    {dim:44} {scores[dim]['score']:>2}/10  "
              f"[{', '.join(judgments[dim]['resolved_ids'][:4]) or 'no citations'}]")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
