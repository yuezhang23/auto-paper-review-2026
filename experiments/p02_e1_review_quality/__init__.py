"""**p02 · use case 2.1 (review metric)** — Co-Reviewer's review-quality measures.

The Co-Reviewer paper contributes two separable things, and they belong in two packages.
Its *architecture* — generate → critique → flag → refine — is a way of producing reviews,
and lives in :mod:`experiments.p02_g2_coreviewer_chain` (use case 1.2). Its *metrics* —
informativeness, conviction, hedging, sentiment-rating coupling, leniency — are a way of
judging any review at all, and live here.

Splitting them is not cosmetic. While the metrics sat inside the chain package they were
only ever computed for the chain's own arms, which is precisely backwards: a measure of
review quality is worth having exactly because it applies to v0, to the bias-controlled
prompt, to DeepReviewer and to the human ceiling as well. This package computes them for
every registered arm, and the chain package now consumes them like any other arm does.

Nothing here costs an API call — every measure is lexical — so re-running is free.
"""

EXPERIMENT = "p02_e1_review_quality"

__all__ = ["EXPERIMENT"]
