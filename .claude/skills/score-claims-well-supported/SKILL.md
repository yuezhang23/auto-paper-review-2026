---
name: score-claims-well-supported
description: Criteria, evidence checklist and calibration traps for scoring whether a paper's claims are backed by its evidence. Invoke when assigning the `claims_well_supported` dimension score.
---

# Claims well supported

You are judging **the fit between what the paper claims and what it shows**. This is a
matching problem, not a quality problem: a modest claim with modest evidence scores well, and
a sweeping claim with strong-but-narrower evidence scores poorly. Your unit of analysis is
the claim, not the experiment.

## Method

1. **Enumerate the headline claims** — from the abstract, the contribution bullets, and the
   conclusion. Usually three to five. Write them down before looking at the evidence.
2. **For each claim, find the specific evidence offered for it.** Name the table, figure,
   theorem, or number.
3. **Ask whether that evidence can carry that claim** — of the right kind, at the right
   scope, measuring the right thing.
4. Score the aggregate, weighting the central claim most heavily.

## The four mismatches to check

**Kind.** Does the metric measure the property claimed? An efficiency claim needs a
cost-vs-quality curve, not a wall-clock number at one operating point. A robustness claim
needs a distribution shift, not a single held-out set. A generalization claim needs an unseen
distribution, not a random split.

**Scope.** Does the evidence cover the claimed domain? "Works for LLMs" tested on one 7B
model at one context length is a scope mismatch. Note the gap explicitly rather than
rejecting the claim outright.

**Strength.** Does the margin survive the noise? One seed, no variance, and a 0.4-point gain
cannot support "significantly outperforms". Ledger `absence` records about variance and seeds
are directly decisive here.

**Causality.** Does the paper show the *proposed mechanism* is what produced the gain, or only
that the gain exists? An unablated multi-part method leaves every claim about *why* it works
unsupported, even when the headline number is real.

## Also weigh

- **Theoretical claims:** are assumptions stated, realistic, and actually satisfied in the
  experiments? A theorem holding under assumptions the experiments violate does not support
  the empirical claim.
- **Transparency:** does the paper state where its claims do *not* hold? Honest scoping is
  strong evidence of well-supported claims, and its absence is a real deduction. A limitations
  section that only lists future work is not scoping.
- **Overclaiming in the abstract** that the body then quietly narrows is one of the most
  reliable negative signals on this dimension. Quote both.

## Calibration traps

- **Do not re-score experimental design.** Whether the baselines were the right ones and
  fairly tuned is `soundness_of_experiments`. Here you ask only whether the evidence
  presented, taken at face value, supports the claims made. The two dimensions will
  correlate; they are not the same question.
- **Do not reward volume.** Twenty tables that all measure the same thing do not support a
  claim about a different thing.
- **Do not penalize a paper for claims it did not make.** Read what is actually claimed. A
  paper that says "we show X on Y" and shows X on Y is well supported even if you wish it had
  studied Z.
- **Negative and exploratory results** are well supported when the paper's claims are
  correspondingly hedged.
