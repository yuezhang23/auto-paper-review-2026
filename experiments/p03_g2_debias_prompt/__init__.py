"""**p03 · use case 1.2 (hybrid)** — LLM-REVal's findings as a Stage-9a intervention.

LLM-REVal documents two ways an LLM reviewer is swayed by things unrelated to merit:
writing style (concision, lexical diversity, reading level) and aversion to papers that
foreground risk, bias, fairness or limitations. :mod:`..p03_e2_style_bias_check` *measures*
whether v0 has them; this package *acts on* the finding by replacing v0's Stage-9a system
prompt with one carrying an explicit fairness clause.

Everything else — generator, tool schema, context, venue — is identical to v0, so a
difference in coverage, calibration or classifier accuracy is attributable to the clause and
nothing else. That is what makes this an ablation rather than an anecdote.
"""

EXPERIMENT = "p03_g2_debias_prompt"
ARM = "debias_prompt"

__all__ = ["EXPERIMENT", "ARM"]
