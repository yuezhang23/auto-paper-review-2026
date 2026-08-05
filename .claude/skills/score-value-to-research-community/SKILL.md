---
name: score-value-to-research-community
description: Criteria, evidence checklist and calibration traps for scoring a paper's practical value to the research community and its open-science contribution. Invoke when assigning the `value_to_research_community` dimension score.
---

# Value to the research community

You are judging **what others get to keep**. Not whether the idea is new (`originality`), not
whether the question matters (`importance_of_research_question`) — whether this paper leaves
behind something the next researcher can pick up and use.

## What to look for

**Reusable artifacts.** Released code, trained weights, a dataset, a benchmark, an evaluation
harness, a leaderboard. Check whether the release is *usable*: is there a real repository, is
the data licensed and documented, does the benchmark come with a protocol and baselines? A
one-line "code will be released upon acceptance" is materially weaker than a working link, and
you should say which one you found.

**Transferable knowledge.** Even with no artifact, a paper can be highly valuable: a negative
result that saves the field from a dead end, a careful failure analysis, a finding that
recalibrates a widely held belief, a well-documented set of hyperparameters that work. Look
for "lessons learned" content that generalizes past this paper's method.

**Enabling infrastructure.** Papers whose main contribution is measurement, tooling,
reproduction, or a survey of a confused literature are often the highest-value papers in a
proceedings, and are routinely underrated because they introduce no method. Rate the value,
not the novelty.

**Extensibility.** Is the method modular enough for others to build on a piece of it, or is it
a monolith that only works as a whole with undisclosed details?

**Ethics and dual use.** Does the paper proactively address foreseeable misuse, dataset bias,
or safety implications where these genuinely arise? Credit substantive treatment; do not
credit a boilerplate paragraph, and do not penalize its absence where the work has no
plausible ethical surface.

## Where the evidence hides

**This is the one dimension for which the paper's administrative sections are real
evidence.** Reproducibility statements, artifact/data availability statements, ethics
statements, licensing, and author-contribution notes are where releases are actually declared
— the abstract usually does not mention them. Read them.

Also check:
- Ledger `resource` and `ethics` records, and `absence` records about code release.
- The experimental setup, for datasets or splits the paper constructed and might be
  contributing.
- Appendices, for prompt templates, hyperparameter tables, and annotation guidelines — all of
  which are reusable artifacts.

## Calibration traps

- **Do not treat this as a second originality score.** A well-engineered reimplementation with
  released code can have high community value and low originality. Score them apart.
- **Do not require an artifact.** Theory papers and analysis papers deliver value as
  knowledge. Ask what a reader can do differently tomorrow.
- **Do not credit promised releases as delivered ones**, and do not assume a missing link
  means no release — anonymized submissions routinely withhold repositories. Report what the
  paper states and score the stated commitment, noting the uncertainty.
- **Do not reward dataset size for its own sake.** A large, undocumented, unlicensed dump is
  worth less than a small, well-specified benchmark.
- Value to the community is not the same as commercial or downstream application value; you
  are judging value to *researchers*.
