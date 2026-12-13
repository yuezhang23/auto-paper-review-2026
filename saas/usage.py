"""Token/cost/latency logging for every LLM call the SaaS layer makes — infra problems
#6 (intermediate-output visibility) and #8 (token usage + model switching).

Every call logs a ``UsageEvent`` row (the usage dashboard's source of truth) and, when
``BRAINTRUST_API_KEY`` is set, a Braintrust span nested under that job's trace (the
intermediate-output viewer). Braintrust is optional and best-effort: a tracing failure must
never fail the paper-processing request it is merely observing.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any

from saas import settings
from saas.db.models import UsageEvent
from saas.db.session import session_scope

logger = logging.getLogger(__name__)

_COST_PER_1K_TOKENS_USD = 0.003  # Anthropic-rate estimate, labelled as such — see docstring below


def log_usage_event(
    *,
    feature: str,
    stage: str,
    vendor: str,
    model: str,
    tokens_in: int,
    tokens_out: int,
    latency_ms: int,
    user_id: str | None = None,
    paper_id: str | None = None,
) -> None:
    """Writes one row. ``cost_usd_estimate`` is explicitly an *estimate* — see
    ``docs/scoring-redesign.md``'s treatment of the same issue in paperlib/scoring: pricing a
    non-Anthropic vendor's tokens at Anthropic's rate is wrong by construction, so it is
    reported as ``cost_basis: anthropic-estimate`` in the API response, never as ground truth.
    """
    db = session_scope()
    try:
        db.add(UsageEvent(
            user_id=user_id,
            paper_id=paper_id,
            feature=feature,
            stage=stage,
            vendor=vendor,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            cost_usd_estimate=round((tokens_in + tokens_out) / 1000 * _COST_PER_1K_TOKENS_USD, 6),
        ))
        db.commit()
    finally:
        db.close()


@contextmanager
def traced_stage(job_trace: "JobTrace | None", stage: str, **metadata: Any):
    """Times one stage and, if a job trace is open, nests it as a Braintrust span.

    Usage::

        with job_trace.stage("ocr") as span:
            paper_md = ocr(...)
            span.log(output={"chars": len(paper_md)})
    """
    start = time.monotonic()
    span = job_trace.span(stage, **metadata) if job_trace is not None else _NullSpan()
    try:
        with span:
            yield span
    finally:
        logger.debug("[usage] stage=%s took %.2fs", stage, time.monotonic() - start)


class _NullSpan:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def log(self, **_kwargs):
        pass


class JobTrace:
    """One Braintrust trace per paper-processing job (OCR → sections → literature → ledger →
    scoring → review), or a complete no-op if Braintrust isn't configured — every pipeline
    stage calls ``job_trace.span(...)`` unconditionally and never has to check."""

    def __init__(self, name: str, **metadata: Any):
        self._logger = None
        if settings.BRAINTRUST_API_KEY:
            try:
                import braintrust

                self._logger = braintrust.init_logger(project=settings.BRAINTRUST_PROJECT)
                self._root = self._logger.start_span(name=name, metadata=metadata)
            except Exception as exc:  # noqa: BLE001 — tracing must never break the pipeline
                logger.warning("[usage] Braintrust init failed, tracing disabled: %s", exc)
                self._logger = None

    def span(self, name: str, **metadata: Any):
        if self._logger is None:
            return _NullSpan()
        try:
            return self._root.start_span(name=name, metadata=metadata)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[usage] Braintrust span failed: %s", exc)
            return _NullSpan()

    def close(self) -> None:
        if self._logger is not None:
            try:
                self._root.end()
            except Exception:  # noqa: BLE001
                pass
