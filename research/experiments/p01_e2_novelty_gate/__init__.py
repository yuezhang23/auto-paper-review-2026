"""**p01 · use case 2.2 (score check)** — is the originality score backed by evidence?

DeepReviewer 2.0's most transferable idea is not its review format; it is the insistence that
a claim about a paper be *checkable against something*. Its novelty gate does that for the
one judgement peer review is worst at: it refuses to accept "this is novel" until each of the
paper's own novelty claims has been put next to concrete prior work **in a matched setting** —
same task, same data regime, comparable constraints — and survived.

Our pipeline emits an `originality` score between 1 and 10 with a rationale and nothing else
behind it. This package builds the evidence the score never had:

1. **Setting** — extract the target's own task, datasets, primary metric and the baselines it
   runs against. The comparability gate is a comparison *between two settings*, so it cannot
   be applied without this half of it.
2. **Claims** — extract at most three novelty claims, verbatim, each with the core mechanism
   another paper would have to also do for the claim to be anticipated.
3. **Adjudication** — put every claim next to a candidate pool and assign one of
   DeepReviewer's four conservative tags: ``supported``, ``partially_overlapping``,
   ``substantially_overlapped``, or ``unclear`` — which is **mandatory when the evidence is
   insufficient**, and is what keeps a thin pool from reading as a novel paper.
4. **Check** — ask whether each arm's originality score tracks that evidence, with the human
   committee's originality score as the control.

Steps 1-3 are arm-independent and paid once per paper. See ``REFERENCE.md`` for the quoted
contract from the authors' released implementation, and where we deviate from it.

**No pseudo-score is manufactured.** It would be easy to map "70% of claims survived" onto a
7/10 and report a tidy error, and it would be meaningless — the mapping, not the evidence,
would be doing the work. Instead the evidence stays on its own scale and the check is a
relationship: does a higher originality score correspond to claims that actually held up?
Plus two failure counts a human can act on — papers scored ≥8 on originality whose claims
mostly did not survive, and the reverse.

**The gate can also be run by DeepReviewer itself.** Steps 1-3 above are a reimplementation of
the authors' contract on a general-purpose API model, which leaves one question the
reimplementation cannot ask of itself: is it the contract that produces these verdicts, or the
judge? ``bundle.py`` exports every prompt and the whole candidate pool into one file,
``notebook/deepreviewer_novelty.ipynb`` runs the three steps through ``WestlakeNLP/DeepReviewer-*``
on Colab, and ``ingest.py`` brings the raw generations back through *this package's* normalizers
and repair policy — so the judge is the only variable. See ``notebook/README.md``. The
notebook generates and nothing else; every judgement rule stays here, where it is tested.

**The candidate pool's limitation is the honest headline.** It is built from the paper's own
cited references, optionally widened with the retrieved neighbours where a cached run
exists. A paper does not cite the work that scoops it, so this pool systematically finds
*self-acknowledged* overlap and misses genuine blind spots. That makes ``anticipated`` a
lower bound and the gate conservative in one specific, statable direction — which is worth
more than a wider pool of unknown provenance.
"""

EXPERIMENT = "p01_e2_novelty_gate"

#: Bumped when a prompt changes, so cached artifacts recompute instead of going stale.
PROMPT_VERSIONS = {"setting": "setting_v1", "claims": "claims_v2",
                   "adjudicate": "adjudicate_v2"}

__all__ = ["EXPERIMENT", "PROMPT_VERSIONS"]
