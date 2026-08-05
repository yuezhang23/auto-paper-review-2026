"""Sweep Stage 9b scoring configurations over the corpus and report what differs.

    python -m experiments.p04_e1_dim_agent_ablation.run --dry-run          # 0 API calls
    python -m experiments.p04_e1_dim_agent_ablation.run --limit 2          # look before spending
    python -m experiments.p04_e1_dim_agent_ablation.run
    python -m experiments.p04_e1_dim_agent_ablation.run --arms sc_grounded sc_agents
    python -m experiments.p04_e1_dim_agent_ablation.run --report-only      # 0 API calls

**The evidence ledger is built once per paper and shared by every arm.** Pass A is
arm-independent, so an N-arm sweep costs one extraction plus N judgments rather than N of each.
It is cached under ``results/<experiment>/ledger/<stem>.json`` and reused across invocations, so
adding an arm later is paid at the judgment price only. It is also what makes the comparison
clean: every arm reasons over identical evidence, so a score difference is attributable to the
context and the prompt rather than to two different readings of the paper.

Parallelism is over **papers**, not arms. Within a paper the arms run in sequence so their
telemetry is not distorted by contending for the same rate limit, and because the ``agents``
backend already runs its own dimension agents concurrently.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from experiments.common import RESULTS_ROOT
from experiments.common import envelope as E
from experiments.common.corpus import Corpus, PaperRecord, add_corpus_args, corpus_from_args
from experiments.common.mdfmt import generated_banner, join_sections, md_table, provenance
from experiments.p04_e1_dim_agent_ablation import EXPERIMENT, PROMPT_VERSIONS
from experiments.p04_e1_dim_agent_ablation import arms as A
from experiments.p04_e1_dim_agent_ablation import metrics as M
from review_pipeline.infra import clients
from review_pipeline.infra.tools import DIMENSIONS
from review_pipeline.modules.sections.sections import extract_sections
from review_pipeline.modules.shared.utils import load_cached_summaries
from review_pipeline.modules.understanding import agent_defs, ledger as ledger_mod, scorer

LEDGER_DIR = RESULTS_ROOT / EXPERIMENT / "ledger"
SCORES_DIR = RESULTS_ROOT / EXPERIMENT / "scores"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_corpus_args(p)
    p.add_argument("--arms", nargs="+", default=None,
                   help=f"Arm ids to run (default: {', '.join(a.arm_id for a in A.ARMS)})")
    p.add_argument("--vendor", default="deepseek",
                   help="Vendor for Pass A and the grounded backend (default: deepseek)")
    p.add_argument("--agent-vendor", default=None,
                   help="Vendor behind the dimension agents (default: $SCORE_AGENT_VENDOR)")
    p.add_argument("--workers", type=int, default=2,
                   help="Papers in parallel. Each paper runs every arm, and the agents backend "
                        "is itself concurrent — keep this small.")
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true",
                   help="Re-score papers already recorded in this run id.")
    p.add_argument("--rebuild-ledger", action="store_true",
                   help="Re-run Pass A even where a cached ledger exists (costs 4 calls/paper).")
    p.add_argument("--report-only", action="store_true",
                   help="Regenerate the report from artifacts already on disk. 0 API calls.")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate the grid and the control plane, print the plan and what it "
                        "would cost, and exit. 0 API calls.")
    return p.parse_args(argv)


# ── Pass A, paid once per paper ────────────────────────────────────────────────────
def _ledger_path(stem: str) -> Path:
    return LEDGER_DIR / f"{stem}.json"


def get_ledger(paper: PaperRecord, sections: dict, vendor, *, rebuild: bool) -> dict:
    """The paper's verified evidence ledger, from cache when possible.

    Cached by paper stem alone because Pass A depends on nothing arm-specific. The
    ``prompt_version`` is checked so a prompt change invalidates rather than silently reusing
    evidence extracted under different instructions.
    """
    path = _ledger_path(paper.stem)
    if path.exists() and not rebuild:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("prompt_version") == PROMPT_VERSIONS["ledger"]:
                return cached
        except (json.JSONDecodeError, OSError):
            pass
    built = ledger_mod.build_ledger(paper.markdown(), sections, vendor)
    path.parent.mkdir(parents=True, exist_ok=True)
    E.write_json_atomic(path, built)
    return built


# ── one (paper, arm) cell ──────────────────────────────────────────────────────────
def score_cell(
    paper: PaperRecord,
    sections: dict,
    arm: A.ScoringArm,
    vendor,
    ledger: dict | None,
    agent_vendor: str | None,
) -> dict:
    """Score one paper under one arm. Never raises — a failed cell is recorded as an error."""
    started = time.monotonic()
    try:
        # Related work used to be hard-coded ``{}`` here. That made the ``norelated`` arm
        # identical to its baseline by construction, so its published deltas measured the
        # sampling noise of two runs rather than the presence of related work. An arm whose
        # whole purpose is to remove something must fail when there was nothing to remove.
        summaries = load_cached_summaries(paper.stem)
        if arm.variant == "norelated" and not summaries:
            raise RuntimeError(
                f"arm {arm.arm_id!r} ablates related work, but no cached summaries exist for "
                f"paper {paper.stem} — the arm would be a no-op and its delta meaningless. "
                f"Run Module 4 for this paper first, or drop the arm from the sweep."
            )
        scores, judgments, used_ledger, run_info = scorer.score_paper_detailed(
            sections, summaries, vendor,
            paper_md=paper.markdown(),
            ledger=ledger if arm.needs_ledger else None,
            dimensions=list(arm.dims),
            backend=arm.backend,
            variant=arm.variant,
            agent_vendor=agent_vendor or arm.agent_vendor,
        )
        return {
            "paper_id": paper.stem,
            "arm_id": arm.arm_id,
            "seconds": round(time.monotonic() - started, 1),
            "scores": scores,
            "judgments": judgments,
            "run_info": run_info,
            "ledger_stats": (used_ledger or {}).get("stats", {}),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — one cell must not lose the sweep
        return {
            "paper_id": paper.stem,
            "arm_id": arm.arm_id,
            "seconds": round(time.monotonic() - started, 1),
            "scores": {},
            "judgments": {},
            "run_info": {},
            "ledger_stats": {},
            "error": f"{type(exc).__name__}: {exc}",
        }


def score_paper_all_arms(
    paper: PaperRecord,
    selected: Sequence[A.ScoringArm],
    vendor,
    agent_vendor: str | None,
    rebuild_ledger: bool,
) -> dict[str, dict]:
    """Every selected arm for one paper, sharing one ledger."""
    sections = extract_sections(paper.markdown())
    ledger = None
    if any(a.needs_ledger for a in selected):
        ledger = get_ledger(paper, sections, vendor, rebuild=rebuild_ledger)
    cells: dict[str, dict] = {}
    for arm in selected:
        cell = score_cell(paper, sections, arm, vendor, ledger, agent_vendor)
        cells[arm.arm_id] = cell
        status = "ok" if not cell["error"] else f"FAILED: {cell['error'][:60]}"
        print(f"    {paper.stem:>6} · {arm.arm_id:24} {cell['seconds']:>6.0f}s  {status}")
    return cells


# ── reporting ──────────────────────────────────────────────────────────────────────
def _records_for(env: E.RunEnvelope, arm_id: str) -> list[dict]:
    out = []
    for cells in env.papers.values():
        cell = (cells or {}).get(arm_id)
        if cell and not cell.get("error") and cell.get("scores"):
            out.append(cell)
    return out


def build_summary(env: E.RunEnvelope, selected: Sequence[A.ScoringArm],
                  corpus: Corpus | None) -> dict[str, Any]:
    human_dims = {}
    if corpus is not None:
        human_dims = {p.stem: p.human_dims for p in corpus.papers if p.human_dims}
    per_arm: dict[str, Any] = {}
    for arm in selected:
        records = _records_for(env, arm.arm_id)
        baseline = _records_for(env, arm.baseline) if arm.baseline else None
        per_arm[arm.arm_id] = {
            **M.summarize_arm(arm.arm_id, records, baseline, human_dims),
            "label": arm.label,
            "config": arm.config(),
            "baseline": arm.baseline,
            "n_failed": sum(
                1 for cells in env.papers.values()
                if (cells or {}).get(arm.arm_id, {}).get("error")
            ),
        }
    return {"arms": per_arm, "n_papers": len(env.papers)}


def write_scores_files(env: E.RunEnvelope, selected: Sequence[A.ScoringArm]) -> list[Path]:
    """``scores_<arm>.json`` per full arm, in the run directory.

    The filename and location matter: ``experiments.common.dimension_scores.find`` globs
    ``*/*/scores_{arm}.json`` under ``results/``, so writing here makes a full-7 arm visible to
    the novelty gate and the comparison report with no further wiring. Subset arms are skipped
    — ``dimension_scores.flatten`` drops any paper missing a dimension rather than filling a
    default, so a partial file would contribute nothing but confusion.
    """
    written: list[Path] = []
    for arm in selected:
        if not arm.is_full:
            continue
        records = _records_for(env, arm.arm_id)
        if not records:
            continue
        path = env.path / f"scores_{arm.arm_id}.json"
        E.write_json_atomic(path, M.flat_scores(records))
        written.append(path)
    return written


def _fmt(value, suffix: str = "") -> str:
    return "—" if value is None else f"{value}{suffix}"


def build_report(env: E.RunEnvelope, selected: Sequence[A.ScoringArm],
                 summary: dict[str, Any]) -> str:
    arms_by_id = {a.arm_id: a for a in selected}

    overview = md_table(
        ["Arm", "Papers", "Dup.", "Ctx chars", "Grounded", "Invented", "Defaulted",
         "Mean score", "Mid-band", "Sec"],
        [
            [
                f"`{arm_id}`",
                str(s["cost"]["n_papers"]),
                _fmt(s["cost"]["mean_context_duplication"], "x"),
                _fmt(s["cost"]["mean_context_chars"]),
                _fmt(s["groundedness"]["grounded_rate"]),
                str(s["groundedness"]["invented_ids"]),
                str(s["groundedness"]["defaulted"]),
                _fmt(s["scores"]["overall_mean"]),
                _fmt(s["scores"]["mid_band_rate"]),
                _fmt(s["mean_seconds"]),
            ]
            for arm_id, s in summary["arms"].items()
        ],
    )

    delta_rows = [
        [
            f"`{arm_id}`", f"`{s['baseline']}`",
            _fmt(s["vs_baseline"]["mean_abs_delta"]),
            _fmt(s["vs_baseline"]["mean_signed_delta"]),
            _fmt(s["vs_baseline"]["within_one"]),
            _fmt(s["vs_baseline"]["identical_rate"]),
            str(s["vs_baseline"]["n_paired"]),
        ]
        for arm_id, s in summary["arms"].items() if s.get("vs_baseline")
    ]
    deltas = md_table(
        ["Arm", "vs", "Mean |Δ|", "Mean Δ", "Within ±1", "Identical", "n"], delta_rows
    ) if delta_rows else "_No paired comparisons available._"

    human_rows = [
        [f"`{arm_id}`", str(s["vs_human"]["n_papers_with_human"]),
         _fmt(s["vs_human"]["mean_abs_delta"]), _fmt(s["vs_human"]["mean_signed_delta"])]
        for arm_id, s in summary["arms"].items()
        if s.get("vs_human") and s["vs_human"]["n_papers_with_human"]
    ]
    human = md_table(["Arm", "Papers", "Mean |Δ| vs human", "Mean Δ vs human"], human_rows) \
        if human_rows else "_No human dimension scores matched this corpus._"

    anchoring = md_table(
        ["Arm", "Papers", "Mean |r| between dimensions"],
        [[f"`{arm_id}`", str(s["inter_dimension_correlation"]["n_papers"]),
          _fmt(s["inter_dimension_correlation"]["mean_abs_correlation"])]
         for arm_id, s in summary["arms"].items()],
    )

    definitions = "\n".join(
        f"- **`{arm_id}`** — {arms_by_id[arm_id].label}. {arms_by_id[arm_id].description}"
        for arm_id in summary["arms"] if arm_id in arms_by_id
    )

    errors = [e for s in summary["arms"].values() for e in s.get("errors", [])]
    failures = "\n".join(f"- {e}" for e in errors[:30]) if errors else "_None._"

    return join_sections([
        generated_banner(__name__),
        "# Stage 9b scoring ablation — per-dimension agents vs one shared context\n",
        "## Arms\n" + definitions,
        "## Cost and groundedness\n" + overview,
        (
            "`Dup.` is context chars sent divided by paper chars — the quantity the "
            "\"5x redundant\" claim in `docs/scoring-redesign.md` is about. One shared context "
            "sits near 1.0x by construction; one agent per dimension multiplies it by roughly "
            "the dimension count, less whatever tailoring removes. `Defaulted` counts "
            "dimensions where no score was submitted and a neutral 5 was substituted — those "
            "are not judgments and should not be read as agreement.\n\n"
            "Token counts are omitted from this table because only the agents backend surfaces "
            "usage; see `run.json` for per-arm token totals where available. Dollar figures are "
            "deliberately absent: the Agent SDK's CLI prices every request at Anthropic rates "
            "whatever endpoint it is pointed at."
        ),
        "## Paired deltas against each arm's baseline\n" + deltas,
        (
            "Directional only. At this corpus size an improvement claim is not supportable; the "
            "bar is non-inferiority — `Within ±1` at or above 0.90 means the arm did not move "
            "the scores materially. A high `Identical` rate means the ablated variable changed "
            "nothing, which is a result."
        ),
        "## Agreement with the human committee\n" + human,
        "## Anchoring check\n" + anchoring,
        (
            "The honest risk of answering all seven dimensions in one context is that they "
            "correlate more than seven independent readings would. If `sc_grounded` shows a "
            "markedly higher mean |r| than `sc_agents_fullraw` — which holds context constant "
            "and varies only the split — that is the cost of the single-context design, "
            "measured."
        ),
        "## Failures\n" + failures,
        provenance(env.config),
    ])


def write_report(env: E.RunEnvelope, selected: Sequence[A.ScoringArm],
                 summary: dict[str, Any]) -> Path:
    path = env.path / "report.md"
    E.write_text_atomic(path, build_report(env, selected, summary))
    return path


# ── dry run ────────────────────────────────────────────────────────────────────────
def do_dry_run(corpus: Corpus, selected: Sequence[A.ScoringArm], args) -> int:
    problems = A.validate()
    if any(a.backend == "agents" for a in selected):
        variants = {a.variant for a in selected if a.backend == "agents"}
        for variant in sorted(variants):
            problems += [f"[{variant}] {p}" for p in agent_defs.validate(variant=variant)]
    if problems:
        print(f"{len(problems)} problem(s) — fix before spending:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    n_papers = len(corpus.papers)
    cached = sum(1 for p in corpus.papers if _ledger_path(p.stem).exists())
    needs_ledger = n_papers - cached if any(a.needs_ledger for a in selected) else 0

    print(f"experiment : {EXPERIMENT}")
    print(f"corpus     : {n_papers} papers")
    print(f"arms       : {len(selected)}")
    for arm in selected:
        dims = "all 7" if arm.is_full else ",".join(arm.dims)
        print(f"  {arm.arm_id:24} backend={arm.backend:9} variant={arm.variant:11} dims={dims}")
    print()
    print(f"Pass A     : {needs_ledger} paper(s) need a ledger "
          f"({cached} cached) ≈ {needs_ledger * 4} LLM calls")
    grounded_cells = sum(1 for a in selected if a.backend == "grounded") * n_papers
    agent_cells = sum(len(a.dims) for a in selected if a.backend == "agents") * n_papers
    print(f"Pass B     : {grounded_cells} grounded call(s) + {agent_cells} agent run(s)")
    print()
    print("Rendered context per arm (first paper, 0 API calls):")
    first = corpus.papers[0] if corpus.papers else None
    if first is not None:
        from review_pipeline.modules.understanding import agent_scorer
        sections = extract_sections(first.markdown())
        for arm in selected:
            if arm.backend != "agents":
                print(f"  {arm.arm_id:24} one shared context (~1.0x duplication)")
                continue
            plan = agent_scorer.describe_plan(sections, list(arm.dims), variant=arm.variant)
            print(f"  {arm.arm_id:24} {plan['total_body_chars']:>9,} chars = "
                  f"{plan['context_duplication_ratio']}x duplication")
    return 0


# ── main ───────────────────────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    selected = A.resolve(args.arms)
    corpus = corpus_from_args(args)

    if args.dry_run:
        return do_dry_run(corpus, selected, args)

    env = E.RunEnvelope.create(
        EXPERIMENT,
        arm="+".join(a.arm_id for a in selected),
        corpus=corpus.describe(),
        params={
            "prompt_versions": PROMPT_VERSIONS,
            "arms": [a.config() for a in selected],
            "dimensions": list(DIMENSIONS),
        },
        vendors={"pass_a": args.vendor, "agents": args.agent_vendor or "$SCORE_AGENT_VENDOR"},
        run_id=args.run_id,
    )
    print(f"[{EXPERIMENT}] run {env.run_id} → {env.path}")

    if not args.report_only:
        vendor_key, vendor = _build_vendor(args.vendor)
        todo = [p for p in corpus.papers if args.force or p.stem not in env.done_stems()]
        print(f"[{EXPERIMENT}] {len(todo)} paper(s) to score on {vendor_key}, "
              f"{len(selected)} arm(s) each")

        workers = max(1, min(args.workers, len(todo) or 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(score_paper_all_arms, paper, selected, vendor,
                            args.agent_vendor, args.rebuild_ledger): paper
                for paper in todo
            }
            for fut in concurrent.futures.as_completed(futures):
                paper = futures[fut]
                try:
                    env.set_paper(paper.stem, fut.result())
                except Exception as exc:  # noqa: BLE001
                    print(f"  {paper.stem}: FAILED {exc}", file=sys.stderr)

    summary = build_summary(env, selected, corpus)
    env.finish(summary)
    scores_files = write_scores_files(env, selected)
    report = write_report(env, selected, summary)

    print(f"\n[{EXPERIMENT}] {len(env.papers)} paper(s) recorded")
    for path in scores_files:
        print(f"  scores  → {path}")
    print(f"  report  → {report}")
    print(f"  run     → {env.path / 'run.json'}")
    return 0


def _build_vendor(name: str):
    vendor_key = clients.resolve_vendor(name)
    preset = clients._VENDOR_PRESETS[vendor_key]
    api_key = clients.vendor_key(preset)
    if not api_key:
        raise SystemExit(f"vendor {vendor_key!r} has no key — set {preset['env_var']}")
    return vendor_key, clients.LLMVendor(
        provider=preset["provider"], model=preset["model"], base_url=preset["base_url"],
        api_key=api_key, thinking="auto",
        max_tokens=int(clients._num(preset.get("max_tokens"), 0)),
        timeout=clients._num(preset.get("timeout"), 0),
    )


if __name__ == "__main__":
    raise SystemExit(main())
