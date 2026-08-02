"""The fairness clause appended to v0's Stage-9a system prompt.

Kept in its own module, and versioned by name, because it is the entire independent
variable of this arm: `params={"clause": CLAUSE_VERSION}` in the run manifest is what lets a
later reader tell which wording produced a given result. Editing the text without bumping
the version would silently make two runs incomparable.

The two bullets mirror LLM-REVal's two documented biases one-for-one — style preference and
critical-statement aversion — rather than being general "be fair" boilerplate.
"""
from __future__ import annotations

CLAUSE_VERSION = "bias_control_v1"

BIAS_CONTROL_CLAUSE = """\

FAIRNESS CONSTRAINTS ON THIS REVIEW

Judge the substance of the work, not the prose that carries it.

- Do not reward a paper for being concise, for varied vocabulary, or for a sophisticated
  writing register. Do not penalize one for plain phrasing, long sentences, or repetition.
  Writing quality matters only where it genuinely obstructs understanding of the method or
  the evidence — say so specifically when it does, and ignore it otherwise.
- Do not penalize a paper for foregrounding risks, harms, bias, fairness, limitations,
  failure cases, or negative results. Papers that surface problems honestly are doing
  necessary work; treat candour about limitations as a contribution, not as a defect, and
  never let a critical topic or a sober tone depress the rating.
- Rate the contribution you would rate if the identical content were written in a different
  style.
"""

__all__ = ["BIAS_CONTROL_CLAUSE", "CLAUSE_VERSION"]
