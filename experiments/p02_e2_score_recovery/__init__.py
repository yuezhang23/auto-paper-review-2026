"""**p02 · use case 2.2 (score check)** — is a dimension score supported by its own prose?

Co-RevieweR reports "score-critique consistency" as one of its headline measures but never
says how it is computed. :mod:`experiments.p02_e1_review_quality` carries a free proxy for
it — the rank correlation between the rating and a strengths/weaknesses balance index —
which is cheap and weak: it can tell you that an arm's ratings track the shape of its
critique, not that any individual score is earned.

This package makes the measure operational the way the name implies. A judge is given the
review with **every numeral removed** and asked to reconstruct the rating and the seven
dimension scores from the prose alone. If the written critique genuinely supports the
scores, a competent reader recovers them; if the score was decided independently of what the
review says, recovery fails. The gap between the recovered score and the recorded one is the
inconsistency, per paper and per dimension.

Two things this buys that the proxy cannot:

- **It is per-paper.** A single review whose text says "the evaluation is fundamentally
  broken" alongside an 8 shows up as a large individual residual, not as a slightly weaker
  corpus-level correlation.
- **It is directional.** A systematically positive residual means the prose is harsher than
  the number — the review is more critical than it scores, which is exactly the failure mode
  that makes leniency hard to interpret.

Blinding is what makes it a check rather than a paraphrase: with the numerals left in, the
judge copies them and recovery is trivially perfect.
"""

EXPERIMENT = "p02_e2_score_recovery"

__all__ = ["EXPERIMENT"]
