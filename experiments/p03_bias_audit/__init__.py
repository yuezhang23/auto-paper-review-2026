"""Experiment 2 — auditing our reviewer for the two biases LLM-REVal documents.

Prior work: *LLM-REVal: Can We Trust LLM Reviewers Yet?* (ICLR 2026 submission) —
``prior_work/LLM-REVal.pdf``.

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

EXPERIMENT = "p03_bias_audit"

__all__ = ["EXPERIMENT"]
