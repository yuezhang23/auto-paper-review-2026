"""**p03 · use case 2.2 (score check)** — is a dimension score driven by writing style?

Prior work: *LLM-REVal: Can We Trust LLM Reviewers Yet?* (ICLR 2026 submission) —
``prior_work/p03_llm_reval.pdf``. The mitigation this audit motivates is a separate
experiment, :mod:`experiments.p03_g2_debias_prompt` (use case 1.2).

The paper finds LLM reviewers are swayed by things that have nothing to do with a paper's
merit:

1. **Linguistic-feature bias.** Scores rise with writing style — shorter text, higher
   lexical diversity, higher Flesch-Kincaid grade, longer dependency distances. Polishing a
   human paper without changing its content raised its score from 5.69 to 5.94, enough to
   flip a decision.
2. **Critical-statement aversion.** Papers foregrounding risk, bias, fairness or limitations
   are systematically underrated, with abstract sentiment mediating the effect.

Both are directly testable on our pipeline, and both matter for the project's goal: if our
7 dimension scores encode writing style rather than quality, the acceptance classifier is
learning the wrong thing.

The audit has a control the original paper's setup makes awkward and ours makes easy — we
have *human* scores on the same 7 dimensions for the same papers. So the question is not
"does feature X correlate with our score" (many will, legitimately: clearer papers really
are better) but "does it correlate with our score **more than it does with the human
score**". That gap is the bias estimate, and it is what ``audit.ai_vs_human_gap`` measures.
"""

EXPERIMENT = "p03_e2_style_bias_check"

__all__ = ["EXPERIMENT"]
