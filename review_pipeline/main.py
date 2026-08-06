#!/usr/bin/env python3
"""
Agentic Academic Paper Reviewer — CLI entry point.

Usage:
    python -m review_pipeline.main --pdf paper.pdf [--venue ICLR] [--output review.md]
                                    [--markdown existing.mmd] [--force-rerun]
                                    [--skip-fulltext-related] [--score-dimensions]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Shared lock so concurrent batch workers serialize their JSON appends.
_SCORES_JSON_LOCK = threading.Lock()

# Where to mirror every per-stage output as a plain JSON file. Survives a
# cache-dir wipe so we can resume any paper without re-spending API calls.
_STEP_OUTPUTS_DIR = Path("step_outputs")


class _PersistentStageCache:
    """Wraps ``StageCache`` with a parallel JSON-on-disk backup.

    Each stage is mirrored to ``step_outputs/<paper_id>/<stage>.json`` (or a
    custom root). If the primary cache dir is wiped (server restart, ephemeral
    storage, manual clean-up) but the backup still exists, ``load()`` re-hydrates
    the primary cache from the JSON file — no API calls re-spent.

    Drop-in for the upstream ``StageCache``: the same ``exists()`` / ``load()``
    / ``save()`` / ``dir`` surface is exposed, so per-stage code in
    ``run_pipeline`` is unchanged.
    """

    def __init__(self, paper_id: str, cache_dir, backup_root: Path = _STEP_OUTPUTS_DIR):
        from review_pipeline.infra.cache import StageCache
        self._upstream = StageCache(paper_id, cache_dir)
        self.paper_id = paper_id
        self._backup_dir = Path(backup_root) / paper_id
        self._backup_dir.mkdir(parents=True, exist_ok=True)

    @property
    def dir(self):
        return self._upstream.dir

    def _backup_path(self, stage: str) -> Path:
        from review_pipeline.infra.cache import canonical_stage
        return self._backup_dir / f"{canonical_stage(stage)}.json"

    def _readable_backup(self, stage: str) -> Path | None:
        """The backup file for ``stage``, accepting a pre-rename filename.

        Backups are named by stage key, so renaming a stage would otherwise orphan every
        paper already on disk and re-spend its API calls. Writes always use the canonical
        name; only reads look for the old one.
        """
        from review_pipeline.infra.cache import _STAGE_ALIASES, canonical_stage, split_stage
        canonical = self._backup_path(stage)
        if canonical.exists():
            return canonical
        base, variant = split_stage(stage)
        wanted = canonical_stage(stage)
        for old, new in _STAGE_ALIASES.items():
            if new != base:
                continue
            legacy = f"{old}@{variant}" if variant else old
            path = self._backup_dir / f"{legacy}.json"
            if path.exists() and wanted == canonical_stage(legacy):
                return path
        return None

    def exists(self, stage: str) -> bool:
        return self._upstream.exists(stage) or self._readable_backup(stage) is not None

    def load(self, stage: str):
        if self._upstream.exists(stage):
            return self._upstream.load(stage)
        bp = self._readable_backup(stage)
        if bp is not None:
            data = json.loads(bp.read_text(encoding="utf-8"))
            # Rehydrate the primary cache so subsequent loads in this run
            # hit it directly without re-reading the backup.
            self._upstream.save(stage, data)
            return data
        return self._upstream.load(stage)  # let upstream raise its usual error

    def save(self, stage: str, data) -> None:
        self._upstream.save(stage, data)
        try:
            tmp = self._backup_path(stage).with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(data, indent=2, default=str, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self._backup_path(stage))
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Could not back up stage %s for %s: %s", stage, self.paper_id, exc,
            )


def migrate_cache_to_step_outputs(
    cache_dir: Path | None = None,
    backup_root: Path = _STEP_OUTPUTS_DIR,
    overwrite: bool = False,
) -> dict:
    """One-shot migration: mirror every stage already present in the primary
    StageCache into the ``step_outputs/<paper>/<stage>.json`` backup layout.

    Use this when ``_PersistentStageCache`` is introduced after some papers
    have already been processed under the old setup. Existing backups are
    preserved unless ``overwrite=True``.

    Returns a counter dict: ``{"papers", "stages_migrated", "stages_skipped"}``.
    """
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from review_pipeline.infra import config
    from review_pipeline.infra.cache import _STAGE_FILES, _TEXT_STAGES

    if cache_dir is None:
        cache_dir = Path(config.CACHE_DIR)
    else:
        cache_dir = Path(cache_dir)
    backup_root = Path(backup_root)
    backup_root.mkdir(parents=True, exist_ok=True)

    counters = {"papers": 0, "stages_migrated": 0, "stages_skipped": 0}

    if not cache_dir.exists():
        logger.warning("Cache dir does not exist: %s", cache_dir)
        return counters

    for paper_dir in sorted(p for p in cache_dir.iterdir() if p.is_dir()):
        counters["papers"] += 1
        backup_dir = backup_root / paper_dir.name
        backup_dir.mkdir(parents=True, exist_ok=True)

        for stage, filename in _STAGE_FILES.items():
            src = paper_dir / filename
            if not src.exists():
                continue
            dst = backup_dir / f"{stage}.json"
            if dst.exists() and not overwrite:
                counters["stages_skipped"] += 1
                continue

            try:
                if stage in _TEXT_STAGES:
                    data = src.read_text(encoding="utf-8")
                else:
                    data = json.loads(src.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not read %s: %s", src, exc)
                continue

            tmp = dst.with_suffix(".json.tmp")
            try:
                tmp.write_text(
                    json.dumps(data, indent=2, default=str, ensure_ascii=False),
                    encoding="utf-8",
                )
                tmp.replace(dst)
                counters["stages_migrated"] += 1
            except (TypeError, ValueError) as exc:
                logger.warning("Could not back up %s/%s: %s", paper_dir.name, stage, exc)
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    return counters


def _append_scores_json(json_path: Path, paper_id: str, scores: dict) -> None:
    """Atomically merge ``{paper_id: scores}`` into the JSON file at json_path.

    Thread-safe: holds a process-wide lock around read-modify-write so concurrent
    batch workers don't clobber each other.
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with _SCORES_JSON_LOCK:
        existing: dict = {}
        if json_path.exists():
            try:
                existing = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Could not parse %s; starting fresh.", json_path)
        existing[paper_id] = scores
        tmp = json_path.with_suffix(json_path.suffix + ".tmp")
        tmp.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        tmp.replace(json_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ICLR-style peer reviews for one or more research papers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Batch examples:
            # All .mmd files found recursively under a directory:
            python -m review_pipeline.main --markdown-dir /content/pdf2md --output-dir /content/reviews

            # Explicit list of files:
            python -m review_pipeline.main --markdown 604.mmd 817.mmd --output-dir /content/reviews

            # Single file (original behaviour):
            python -m review_pipeline.main --markdown paper.mmd --output review.md
            """,
    )
    # ── Input ────────────────────────────────────────────────────────────────
    parser.add_argument("--pdf", default=None,
                        help="Path to a single input PDF, converted to markdown via MinerU "
                             "(or the local text layer). Used when --markdown is absent.")
    parser.add_argument("--pdf_name", default=None, help="Paper ID for a single PDF run (defaults to PDF stem).")
    parser.add_argument("--markdown",
        nargs="+",
        default=None,
        metavar="FILE",
        help="One or more .md/.mmd markdown files — the cheapest input, no conversion. For a single file you may also pass --output.",
    )
    parser.add_argument("--markdown-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory to search for .md files (searched recursively). "
            "Mutually exclusive with --markdown."
        ),
    )
    parser.add_argument("--arxiv-id",
        dest="arxiv_id",
        default=None,
        metavar="ID",
        help=(
            "arXiv ID of a single target paper (e.g. 2405.18881). Fetches the paper's "
            "metadata and, if no --markdown/cached markdown is available, downloads the "
            "PDF and converts it. May be combined with --markdown (metadata only, no download)."
        ),
    )
    # ── Output ───────────────────────────────────────────────────────────────
    parser.add_argument("--output", default=None, help="Output path for a single-file run.")
    parser.add_argument("--output-dir",
        default='out/',
        metavar="DIR",
        help="Output directory for batch runs. Review files are written as <stem>.md inside this dir.",
    )
    # ── Pipeline options ─────────────────────────────────────────────────────
    parser.add_argument("--venue", default="ICLR", help="Target venue (default: ICLR).")
    parser.add_argument("--cutoff-date", default=None, metavar="YYYY-MM-DD",
                        help="The target's submission date. Related work published after it is "
                             "excluded from retrieval (and reported, never silently dropped). "
                             "Default: inferred — the target's arXiv date when known, else the "
                             "paper's own bibliography floored by the venue deadline. Pass this "
                             "when you know the real date; inference is a lower bound.")
    parser.add_argument("--workers",
        type=int,
        default=None,
        metavar="N",
        help="Number of papers to process in parallel (default: PIPELINE_WORKERS from config).",
    )
    parser.add_argument("--force-rerun",
        action="store_true",
        help="Ignore all cached results and rerun every stage.",
    )
    parser.add_argument("--skip-fulltext-related",
        dest="skip_fulltext_related",
        action="store_true",
        help=(
            "Use abstracts only for related papers — skips downloading and converting their "
            "PDFs. Cheaper, and the default in every experiment arm."
        ),
    )
    parser.add_argument("--skip-related-work",
        dest="skip_related",
        action="store_true",
        help=(
            "Skip the optional related-work path entirely (Module 3 Literature Search + "
            "Module 4B Related Understanding). The review/score is then produced from the "
            "target paper alone, with no related-work context."
        ),
    )
    parser.add_argument("--score-dimensions",
        action="store_true",
        help=(
            "Run Stage 9-b instead of the default review: score the paper on the 7 "
            "quality dimensions (or the subset given by --dimensions)."
        ),
    )
    parser.add_argument("--score-backend",
        choices=("grounded", "agents"), default=None,
        help=(
            "Stage 9-b backend (default: grounded, or $SCORE_BACKEND). 'grounded' scores every "
            "requested dimension in one context, each citing a verified evidence ledger. "
            "'agents' runs one Claude Agent SDK agent per dimension in parallel, each "
            "configured from .claude/scoring-agents/score-<dimension>.md — cheaper for a single "
            "dimension, and the backend that makes per-dimension context an ablation variable."
        ),
    )
    parser.add_argument("--dimensions",
        default=None, metavar="D1,D2",
        help=(
            "Comma-separated subset of quality dimensions to score (default: all 7). Only the "
            "requested dimensions are computed and written; nothing is padded with a neutral "
            "default. Cached separately per subset."
        ),
    )
    parser.add_argument("--agent-variant",
        default="default", metavar="NAME",
        help=(
            "With --score-backend agents: the ablation arm from "
            ".claude/scoring-agents/variants.yaml "
            "(e.g. fullraw, silent, noledger, noweb). Default: 'default'."
        ),
    )
    parser.add_argument("--list-dimensions",
        action="store_true",
        help="Print the dimension keys and the available agent variants, then exit.",
    )
    parser.add_argument("--validate-agents",
        action="store_true",
        help=(
            "Check the .claude/scoring-agents/ control plane (schema, hooks, skills, "
            "section recipes) "
            "and exit. Costs nothing; run it before a sweep."
        ),
    )
    parser.add_argument("--migrate-cache",
        action="store_true",
        help=(
            "One-shot: mirror every stage already in the primary cache "
            f"into {_STEP_OUTPUTS_DIR}/<paper>/<stage>.json and exit. "
            "Use this after introducing the persistent-cache wrapper to "
            "back-fill papers processed under the old setup."
        ),
    )
    parser.add_argument("--migrate-cache-overwrite",
        action="store_true",
        help="With --migrate-cache: overwrite any existing backup files.",
    )
    # ── API keys ─────────────────────────────────────────────────────────────
    parser.add_argument("--anthropic-api-key", default=None, help="Anthropic API key.")
    parser.add_argument("--tavily-api-key", default=None, help="Tavily API key.")

    # Generic LLM vendor (OpenAI-compatible). Defaults come from config.LLM_*
    # (which fall back to the legacy DEEPSEEK_* env vars).
    parser.add_argument("--llm-api-key", default=None,
                        help="API key for the generation/scoring LLM vendor.")
    parser.add_argument("--deepseek-api-key", dest="llm_api_key", default=None,
                        help="Deprecated alias for --llm-api-key.")
    parser.add_argument("--llm-base-url", default=None,
                        help="Base URL of the OpenAI-compatible LLM endpoint "
                             "(e.g. https://api.openai.com/v1, https://openrouter.ai/api/v1).")
    parser.add_argument("--llm-model", default=None,
                        help="Model name for the LLM vendor (overrides config.LLM_MODEL).")
    parser.add_argument("--llm-provider", default=None,
                        help="Vendor key used to shape reasoning params "
                             "(e.g. deepseek, openai). Overrides config.LLM_PROVIDER.")
    return parser.parse_args()


def run_pipeline(
    paper_id: str,
    pdf_path: Path,
    venue: str = "ICLR",
    output_path: Path | None = None,
    force_rerun: bool = True,
    skip_fulltext_related: bool = False,
    skip_related: bool = False,
    markdown_path: Path | None = None,
    arxiv_id: str | None = None,
    cutoff_date: str | None = None,
    score_dimensions: bool = False,
    score_backend: str | None = None,
    dimensions: tuple[str, ...] | None = None,
    agent_variant: str = "default",
    anthropic_api_key: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_provider: str | None = None,
    deepseek_api_key: str | None = None,  # legacy alias for llm_api_key
) -> str:
    """Execute all pipeline stages with per-stage caching. Returns output file path."""
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from review_pipeline.infra import config
    from review_pipeline.infra.clients import PipelineClients
    from review_pipeline.modules import PipelineContext, ReviewPipeline

    config.apply_llm_overrides(
        provider=llm_provider,
        api_key=llm_api_key or deepseek_api_key,
        base_url=llm_base_url,
        model=llm_model,
    )

    clients = PipelineClients.build(
        anthropic_key=anthropic_api_key,
        tavily_key=tavily_api_key,
    )

    cache_key = paper_id or (
        markdown_path.stem if markdown_path else (arxiv_id or pdf_path.stem)
    )
    cache = _PersistentStageCache(cache_key, config.CACHE_DIR)

    # Build the per-run context and hand it to the OO pipeline. Each flowchart
    # module (Markdown → Classification → Literature Search → Understanding →
    # Review) owns its cached stage(s); see review_pipeline.modules.
    ctx = PipelineContext(
        paper_id=paper_id,
        cache_key=cache_key,
        cache=cache,
        clients=clients,
        venue=venue,
        cutoff_date=cutoff_date,
        force_rerun=force_rerun,
        skip_fulltext_related=skip_fulltext_related,
        skip_related=skip_related,
        score_dimensions=score_dimensions,
        score_backend=score_backend,
        score_dimension_subset=tuple(dimensions) if dimensions else None,
        agent_variant=agent_variant,
        pdf_path=Path(pdf_path) if pdf_path is not None else None,
        markdown_path=Path(markdown_path) if markdown_path is not None else None,
        arxiv_id=arxiv_id,
        output_path=Path(output_path) if output_path is not None else None,
    )
    result = ReviewPipeline(ctx).run()

    # ── Persist the final artifact ────────────────────────────────────────────
    # File writing stays here (not in the module) so the batch-safe append lock
    # in _append_scores_json lives in one place.
    if result["mode"] == "score":
        json_path = Path(output_path) if output_path else Path("out/ai_results.json")
        _append_scores_json(json_path, cache_key, result["scores"])
        return str(json_path)

    output_md = result["output_md"]
    if output_path is None:
        return ""
    output_path = Path(output_path)
    # A directory here is a typo for --output-dir, not something to clear out of the way.
    # This used to shutil.rmtree() it, so `--output out/` deleted every review in out/.
    if output_path.is_dir():
        raise IsADirectoryError(
            f"--output must name a file, but {output_path} is a directory. "
            "Use --output-dir for batch output."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output_md, encoding="utf-8")
    return str(output_path)


def run_pipeline_batch(
    papers: list[dict],
    max_workers: int = None,
    anthropic_api_key: str | None = None,
    llm_api_key: str | None = None,
    tavily_api_key: str | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_provider: str | None = None,
    deepseek_api_key: str | None = None,  # legacy alias for llm_api_key
) -> list[str]:
    """Process multiple papers in parallel. Returns list of output file paths.

    Each entry in `papers` is a dict of kwargs forwarded to run_pipeline()
    (paper_id, pdf_path, markdown_path, output_path, venue, …).

    max_workers defaults to config.PIPELINE_WORKERS. Tune it to stay within
    DeepSeek's rate limit — each paper issues ~17 API calls, so 3 workers
    means ~51 concurrent requests during Stage 8.

    Example Colab usage::

        from review_pipeline.main import run_pipeline_batch
        from pathlib import Path

        papers = [
            dict(paper_id="604", pdf_path=Path("placeholder.pdf"),
                 markdown_path=Path("/content/.../604.md"),
                 output_path="/content/.../604.md")
            for name in names[:200]
            if Path(f".../{name}.md").exists()
        ]
        results = run_pipeline_batch(
            papers,
            anthropic_api_key=ANTHROPIC_API_KEY,
            deepseek_api_key=DEEPSEEK_API_KEY,
            tavily_api_key=TAVILY_API_KEY,
        )
    """
    import concurrent.futures
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from review_pipeline.infra import config

    max_workers = max_workers or config.PIPELINE_WORKERS

    common = dict(
        anthropic_api_key=anthropic_api_key,
        llm_api_key=llm_api_key or deepseek_api_key,
        tavily_api_key=tavily_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_provider=llm_provider,
    )
    outputs: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(run_pipeline, **{**paper, **common}): paper.get("paper_id", "?")
            for paper in papers
        }
        for fut in concurrent.futures.as_completed(futures):
            paper_id = futures[fut]
            try:
                path = fut.result()
                outputs.append(path)
                print(f"  [batch] Done: {paper_id} → {path}")
            except Exception as exc:
                print(f"  [batch] Failed: {paper_id}: {exc}")
                logger.warning("Pipeline failed for %s: %s", paper_id, exc)
    return outputs


def _parse_dimensions(raw: str | None) -> tuple[str, ...] | None:
    """``"originality, clarity_of_writing"`` → validated tuple, or None for all 7."""
    from review_pipeline.modules.understanding.scorer import resolve_dimensions
    if not raw:
        return None
    try:
        return tuple(resolve_dimensions([d for d in raw.replace(" ", "").split(",") if d]))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)


def main():
    args = parse_args()

    # ── Zero-cost introspection paths — run before anything else and exit ─────
    if args.list_dimensions:
        from review_pipeline.infra.tools import DIMENSIONS
        from review_pipeline.modules.understanding import agent_scorer
        print("Quality dimensions (--dimensions):")
        for dim in DIMENSIONS:
            print(f"  {dim}")
        print("\nAgent variants (--agent-variant, with --score-backend agents):")
        for name in agent_scorer.available_variants():
            print(f"  {name}")
        return

    if args.validate_agents:
        from review_pipeline.modules.understanding import agent_scorer
        problems = agent_scorer.validate(variant=args.agent_variant)
        if problems:
            print(f"{len(problems)} problem(s) in {agent_scorer.SCORING_AGENTS_DIR}:",
                  file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            sys.exit(1)
        agents = agent_scorer.load_agents(variant=args.agent_variant)
        print(f"{len(agents)} agent(s) valid (variant={args.agent_variant}):")
        for dim, agent in agents.items():
            print(f"  {dim:44} {agent.source.name:52} "
                  f"web={'yes' if agent.allow_web else 'no ':3} "
                  f"raw_roles={len(agent.sections.raw)}")
        return

    # One-shot migration path — runs before everything else and exits.
    if args.migrate_cache:
        counts = migrate_cache_to_step_outputs(
            overwrite=args.migrate_cache_overwrite,
        )
        print(
            f"Migration done: {counts['papers']} papers scanned, "
            f"{counts['stages_migrated']} stage files backed up, "
            f"{counts['stages_skipped']} already present (skipped)."
        )
        return

    api_kwargs = dict(
        anthropic_api_key=args.anthropic_api_key,
        llm_api_key=args.llm_api_key,
        tavily_api_key=args.tavily_api_key,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        llm_provider=args.llm_provider,
    )
    pipeline_kwargs = dict(
        venue=args.venue,
        cutoff_date=args.cutoff_date,
        force_rerun=args.force_rerun,
        skip_fulltext_related=args.skip_fulltext_related,
        skip_related=args.skip_related,
        score_dimensions=args.score_dimensions,
        score_backend=args.score_backend,
        dimensions=_parse_dimensions(args.dimensions),
        agent_variant=args.agent_variant,
        **api_kwargs,
    )

    # ── Collect markdown files ────────────────────────────────────────────────
    md_files: list[Path] = []

    if args.markdown_dir and args.markdown:
        print("Error: --markdown-dir and --markdown are mutually exclusive.", file=sys.stderr)
        sys.exit(1)

    if args.markdown_dir:
        md_dir = Path(args.markdown_dir)
        if not md_dir.is_dir():
            print(f"Error: --markdown-dir is not a directory: {md_dir}", file=sys.stderr)
            sys.exit(1)
        md_files = sorted(md_dir.rglob("*.md"))
        if not md_files:
            print(f"Error: no .md files found under {md_dir}", file=sys.stderr)
            sys.exit(1)

    elif args.markdown:
        for p in args.markdown:
            path = Path(p)
            if not path.exists():
                print(f"Warning: markdown file not found, skipping: {path}", file=sys.stderr)
            else:
                md_files.append(path)
        if not md_files:
            print("Error: none of the provided --markdown files exist.", file=sys.stderr)
            sys.exit(1)

    # ── arXiv-ID mode (single paper) ──────────────────────────────────────────
    # Fetch metadata + reuse a provided/cached markdown, else download + convert.
    if args.arxiv_id:
        if args.markdown_dir or len(md_files) > 1:
            print(
                "Error: --arxiv-id is single-paper only (not compatible with "
                "--markdown-dir or multiple --markdown files).",
                file=sys.stderr,
            )
            sys.exit(1)
        output = run_pipeline(
            paper_id=args.pdf_name or args.arxiv_id,
            arxiv_id=args.arxiv_id,
            pdf_path=Path(args.pdf) if args.pdf else Path("placeholder.pdf"),
            markdown_path=md_files[0] if md_files else None,
            output_path=args.output,
            **pipeline_kwargs,
        )
        print(f"\nDone. Output saved to: {output}")
        return

    # ── Single-file mode (PDF without markdown) ───────────────────────────────
    if not md_files:
        if not args.pdf:
            print("Error: provide --markdown, --markdown-dir, --arxiv-id, or --pdf.", file=sys.stderr)
            sys.exit(1)
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"Error: PDF not found: {pdf_path}", file=sys.stderr)
            sys.exit(1)
        output = run_pipeline(
            paper_id=args.pdf_name,
            pdf_path=pdf_path,
            output_path=args.output,
            **pipeline_kwargs,
        )
        print(f"\nDone. Output saved to: {output}")
        return

    # ── Single-file mode (one markdown file + --output) ───────────────────────
    if len(md_files) == 1 and args.output:
        md_path = md_files[0]
        output = run_pipeline(
            paper_id=args.pdf_name or md_path.stem,
            pdf_path=Path("placeholder.pdf"),
            markdown_path=md_path,
            output_path=args.output,
            **pipeline_kwargs,
        )
        print(f"\nDone. Output saved to: {output}")
        return

    # ── Batch mode ────────────────────────────────────────────────────────────
    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    # In --score-dimensions mode every paper appends to ONE shared JSON file.
    # Skip papers that are already keys in that file.
    shared_scores_json: Path | None = None
    already_scored: set[str] = set()
    if args.score_dimensions:
        # The filename carries the scoring configuration. Two backends, two dimension subsets
        # or two agent variants produce different numbers for the same paper, and a single
        # ai_results.json would both mix them and — via the already-scored skip below — make
        # the second configuration a no-op that silently reports the first one's scores.
        from review_pipeline.modules.understanding.scorer import (
            DEFAULT_BACKEND, resolve_backend,
        )
        backend = resolve_backend(args.score_backend)
        dims = _parse_dimensions(args.dimensions)
        tag_parts = [] if backend == DEFAULT_BACKEND else [backend]
        if dims:
            tag_parts.append("-".join(d[:4] for d in dims))
        if backend == "agents" and args.agent_variant != "default":
            tag_parts.append(args.agent_variant)
        tag = ("." + ".".join(tag_parts)) if tag_parts else ""
        shared_scores_json = (
            output_dir / f"ai_results{tag}.json" if output_dir
            else Path(f"out/ai_results{tag}.json")
        )
        if shared_scores_json.exists():
            try:
                already_scored = set(
                    json.loads(shared_scores_json.read_text(encoding="utf-8")).keys()
                )
            except json.JSONDecodeError:
                pass

    papers = []
    for md_path in md_files:
        stem = md_path.stem
        if args.score_dimensions:
            if stem in already_scored:
                print(f"  Skipping {stem} — already in {shared_scores_json.name}.")
                continue
            out_path: str | None = str(shared_scores_json)
        else:
            md_out = (output_dir / f"{stem}.md") if output_dir else None
            if md_out and md_out.exists():
                print(f"  Skipping {stem} — output already exists.")
                continue
            out_path = str(md_out) if md_out else None

        papers.append(dict(
            paper_id=stem,
            pdf_path=Path("placeholder.pdf"),
            markdown_path=md_path,
            output_path=out_path,
            **pipeline_kwargs,
        ))

    if not papers:
        print("All papers already have output files. Nothing to do.")
        return

    print(f"\nBatch: {len(papers)} papers, {args.workers or 'default'} workers.\n")
    results = run_pipeline_batch(papers, max_workers=args.workers, **api_kwargs)
    print(f"\nDone. {len(results)} papers processed.")

if __name__ == "__main__":
    main()
