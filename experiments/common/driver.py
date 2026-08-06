"""Run the baseline pipeline under an experiment arm.

Why this is a separate driver rather than a refactor of ``main.run_pipeline``:

- ``run_pipeline`` builds the cache and runs the pipeline in one expression
  (``main.py:335,356``), so an arm cannot substitute either without three new parameters
  that no baseline caller would ever pass.
- It calls ``config.apply_llm_overrides`` **per paper**, mutating module-level globals from
  worker threads. That is harmless while every paper shares one config and actively wrong
  the moment two arms differ by model — so arm-level vendor resolution has to live outside it.
- It owns artifact persistence with hardcoded ``out/ai_results.json`` fallbacks, which
  collides with the ``experiments/results/`` convention (and ``out/`` is git-ignored).

``review_pipeline/eval/retrieval_overlap.py:217`` already drives the modules directly, so
this is an established pattern here, not a new one. Everything below reuses
``PipelineContext``, ``ReviewPipeline`` and all five modules unmodified.

**Arms run sequentially, papers within an arm in parallel.** ``PipelineClients.build()``
snapshots the environment into ``LLMVendor`` objects, so two arms with different models
cannot share a process-wide client set safely.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from experiments.common.cache import ArmStageCache
from experiments.common.corpus import Corpus, PaperRecord
from experiments.common.envelope import short_hash

#: The five module attributes ``ReviewPipeline.run()`` reads. Overriding one of these is
#: how an arm swaps a flowchart box.
PIPELINE_SLOTS = ("markdown", "sections", "literature",
                  "related_understanding", "target_understanding")

_PLACEHOLDER_PDF = Path("placeholder.pdf")


@dataclass(frozen=True)
class ArmSpec:
    """One experimental condition."""

    experiment: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    #: ``{slot: factory}`` — factories are called per paper so modules stay stateless.
    module_overrides: dict[str, Callable[[], Any]] = field(default_factory=dict)
    #: Stage keys that must NOT be shared with sibling arms.
    private_stages: frozenset[str] = frozenset()
    #: Environment overrides applied for the whole arm (e.g. ``LLM_REVIEW_MODEL``).
    env: dict[str, str] = field(default_factory=dict)
    venue: str = "ICLR"
    skip_related: bool = True
    skip_fulltext_related: bool = True
    score_dimensions: bool = False
    #: Expected LLM calls per paper — used by ``--dry-run`` to price a run before spending.
    calls_per_paper: int = 0

    def fingerprint(self) -> str:
        return short_hash({"experiment": self.experiment, "arm": self.name,
                           "params": self.params, "env": self.env}, 8)

    def describe(self) -> dict:
        return {
            "experiment": self.experiment,
            "arm": self.name,
            "params": self.params,
            "module_overrides": sorted(self.module_overrides),
            "private_stages": sorted(self.private_stages),
            "env": self.env,
            "venue": self.venue,
            "skip_related": self.skip_related,
            "skip_fulltext_related": self.skip_fulltext_related,
            "score_dimensions": self.score_dimensions,
            "fingerprint": self.fingerprint(),
        }


@dataclass
class PaperOutcome:
    stem: str
    ok: bool
    seconds: float = 0.0
    result: dict | None = None
    data: dict = field(default_factory=dict)
    error: str | None = None
    traceback: str | None = None

    def summary(self) -> dict:
        out = {"stem": self.stem, "ok": self.ok, "seconds": round(self.seconds, 2)}
        if self.error:
            out["error"] = self.error
        return out


def assert_pipeline_contract() -> None:
    """Fail loudly if the baseline drifts away from what this driver assumes."""
    from review_pipeline.modules.base import PipelineContext
    from review_pipeline.modules.orchestrator import ReviewPipeline

    missing = [s for s in PIPELINE_SLOTS
               if s not in ReviewPipeline.__init__.__code__.co_names
               and not hasattr(ReviewPipeline, s)]
    if missing:
        raise RuntimeError(
            f"ReviewPipeline no longer sets {missing}; experiments/common/driver.py "
            f"swaps modules by attribute and must be updated alongside the baseline."
        )
    required_fields = {"paper_id", "cache_key", "cache", "clients", "venue", "force_rerun",
                       "skip_related", "skip_fulltext_related", "score_dimensions",
                       "markdown_path", "pdf_path", "output_path", "data"}
    have = set(PipelineContext.__dataclass_fields__)
    if not required_fields <= have:
        raise RuntimeError(
            f"PipelineContext is missing {sorted(required_fields - have)}; "
            f"experiments/common/driver.py must be updated alongside the baseline."
        )


@contextlib.contextmanager
def arm_environment(arm: ArmSpec):
    """Apply ``arm.env`` for the duration of the block, then restore it exactly.

    Not thread-safe by construction — which is precisely why arms run sequentially.
    """
    if not arm.env:
        yield
        return
    saved = {k: os.environ.get(k) for k in arm.env}
    os.environ.update(arm.env)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def build_clients(arm: ArmSpec):
    """One ``PipelineClients`` per arm, built under that arm's environment."""
    from review_pipeline.infra.clients import PipelineClients
    with arm_environment(arm):
        return PipelineClients.build()


def describe_vendors(clients) -> dict[str, str]:
    """``{stage: vendor description}`` for the run manifest."""
    out: dict[str, str] = {}
    for stage, vendor in getattr(clients, "vendors", {}).items():
        try:
            out[stage] = vendor.describe()
        except Exception:
            out[stage] = repr(vendor)
    return out


def build_context(
    paper: PaperRecord,
    arm: ArmSpec,
    clients,
    *,
    force_rerun: bool = False,
    cache_roots: tuple[Path | None, Path | None] = (None, None),
):
    from review_pipeline.modules.base import PipelineContext

    cache = ArmStageCache(
        paper.stem,
        experiment=arm.experiment,
        arm=arm.name,
        private_stages=arm.private_stages,
        primary_root=cache_roots[0],
        mirror_root=cache_roots[1],
    )
    return PipelineContext(
        paper_id=paper.stem,
        cache_key=paper.stem,
        cache=cache,
        clients=clients,
        venue=arm.venue,
        force_rerun=force_rerun,
        skip_fulltext_related=arm.skip_fulltext_related,
        skip_related=arm.skip_related,
        score_dimensions=arm.score_dimensions,
        pdf_path=_PLACEHOLDER_PDF,
        markdown_path=paper.markdown_path,
        output_path=None,          # this layer owns persistence, not the pipeline
    )


def build_pipeline(ctx, arm: ArmSpec):
    """A ``ReviewPipeline`` with this arm's module swaps applied."""
    from review_pipeline.modules.orchestrator import ReviewPipeline

    pipeline = ReviewPipeline(ctx)
    for slot, factory in arm.module_overrides.items():
        if slot not in PIPELINE_SLOTS:
            raise KeyError(f"unknown pipeline slot {slot!r}; expected one of {PIPELINE_SLOTS}")
        setattr(pipeline, slot, factory())
    return pipeline


#: Default retries per paper. The workhorse model intermittently emits malformed JSON in
#: tool-call arguments, and the baseline's `call_tool_json` only retries when a tool call is
#: *absent*, not when its arguments fail to parse — so a clean run drops a few papers. A
#: retry is safe because completed stages are cached: only the failed stage recomputes.
DEFAULT_RETRIES = 2


def run_paper(paper: PaperRecord, arm: ArmSpec, clients, *,
              force_rerun: bool = False,
              retries: int = DEFAULT_RETRIES,
              cache_roots: tuple[Path | None, Path | None] = (None, None)) -> PaperOutcome:
    """Run one paper under one arm. Never raises — failures come back as an outcome."""
    started = time.monotonic()
    attempts: list[str] = []
    for attempt in range(1, max(1, retries) + 1):
        try:
            # Only the first attempt honours force_rerun; a retry must be free to reuse the
            # stages that already succeeded and redo only the one that blew up.
            ctx = build_context(paper, arm, clients,
                                force_rerun=force_rerun and attempt == 1,
                                cache_roots=cache_roots)
            result = build_pipeline(ctx, arm).run()
            return PaperOutcome(stem=paper.stem, ok=True, seconds=time.monotonic() - started,
                                result=result, data=ctx.data,
                                error=None if attempt == 1 else f"recovered after {attempt} attempts")
        except Exception as exc:  # noqa: BLE001 - one bad paper must not kill the sweep
            attempts.append(f"{type(exc).__name__}: {exc}")
            last_tb = traceback.format_exc()
            if attempt < max(1, retries):
                print(f"  [{arm.name}] {paper.stem}: attempt {attempt} failed "
                      f"({attempts[-1]}); retrying")
    return PaperOutcome(stem=paper.stem, ok=False, seconds=time.monotonic() - started,
                        error=" | ".join(attempts), traceback=last_tb)


def run_corpus(
    corpus: Corpus | Iterable[PaperRecord],
    arm: ArmSpec,
    *,
    clients=None,
    workers: int | None = None,
    force_rerun: bool = False,
    retries: int = DEFAULT_RETRIES,
    skip: Iterable[str] = (),
    on_result: Callable[[PaperOutcome], None] | None = None,
    cache_roots: tuple[Path | None, Path | None] = (None, None),
) -> dict[str, PaperOutcome]:
    """Run every paper under one arm, in parallel, with per-paper failure isolation.

    ``skip`` is the resume set (usually ``envelope.done_stems()``). ``on_result`` is called
    once per completed paper under a lock, which is where the caller flushes its envelope.
    """
    assert_pipeline_contract()
    papers = [p for p in corpus if p.stem not in set(skip)]
    if not papers:
        return {}

    if workers is None:
        from review_pipeline.infra import config
        workers = getattr(config, "PIPELINE_WORKERS", 3)
    workers = max(1, min(workers, len(papers)))

    owns_clients = clients is None
    if owns_clients:
        clients = build_clients(arm)

    outcomes: dict[str, PaperOutcome] = {}
    lock = threading.Lock()

    with arm_environment(arm):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_paper, paper, arm, clients, force_rerun=force_rerun,
                            retries=retries, cache_roots=cache_roots): paper.stem
                for paper in papers
            }
            for future in concurrent.futures.as_completed(futures):
                outcome = future.result()  # run_paper never raises
                with lock:
                    outcomes[outcome.stem] = outcome
                    if on_result is not None:
                        on_result(outcome)
                if outcome.ok:
                    status = f"ok ({outcome.error})" if outcome.error else "ok"
                else:
                    status = f"FAILED — {outcome.error}"
                print(f"  [{arm.name}] {outcome.stem}: {status} ({outcome.seconds:.1f}s)")
    return outcomes


def estimate_cost(corpus: Corpus | Sequence[PaperRecord], arms: Sequence[ArmSpec],
                  *, skip: Iterable[str] = ()) -> dict:
    """What a sweep would spend, printed by ``--dry-run`` before anything is charged.

    Token counts are a rough character/4 estimate of the paper text each arm carries in its
    prompt — enough to catch an order-of-magnitude mistake before it becomes a bill.
    """
    skip = set(skip)
    papers = [p for p in corpus if p.stem not in skip]
    chars = sum(len(p.markdown()) for p in papers if p.markdown_path)
    per_arm = []
    total_calls = 0
    for arm in arms:
        calls = arm.calls_per_paper * len(papers)
        total_calls += calls
        per_arm.append({"arm": arm.name, "papers": len(papers),
                        "calls_per_paper": arm.calls_per_paper, "calls": calls})
    return {
        "papers": len(papers),
        "skipped": len(skip),
        "arms": per_arm,
        "total_calls": total_calls,
        "approx_input_tokens": int(total_calls * (chars / max(1, len(papers))) / 4),
        "note": "Rough estimate: assumes each call carries the full paper text. "
                "Cache hits and shared stages reduce this substantially on a rerun.",
    }


def print_cost_estimate(estimate: dict) -> None:
    print(f"\nDry run — {estimate['papers']} papers"
          + (f" ({estimate['skipped']} already done, skipped)" if estimate["skipped"] else ""))
    for row in estimate["arms"]:
        print(f"  {row['arm']:<24} {row['calls_per_paper']:>3} calls/paper "
              f"→ {row['calls']:>5} calls")
    print(f"  {'TOTAL':<24} {'':>3}            → {estimate['total_calls']:>5} calls, "
          f"~{estimate['approx_input_tokens'] / 1e6:.2f}M input tokens")
    print(f"  {estimate['note']}")
