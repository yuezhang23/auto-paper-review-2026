---
name: score-clarity-of-writing
description: Criteria, evidence checklist and calibration traps for scoring the exposition and clarity of a paper. Invoke when assigning the `clarity_of_writing` dimension score.
---

# Clarity of writing

You are judging **whether the paper successfully transfers its content into a competent
reader's head**. The operational test: could a graduate student in this subfield reimplement
the method and reproduce the experimental design from this text alone? Everything else on this
dimension is secondary to that.

You are the one agent for whom the *text itself* is the evidence, not a proxy for something
else. Read the prose as written.

## What to check

**Recoverability of the method.** Walk the method section as if implementing it. Is every
symbol defined before use? Is the training objective written out? Are the inputs, outputs,
shapes, and the order of operations unambiguous? A method that can only be guessed at is the
most serious clarity failure there is, regardless of how polished the surrounding prose is.

**Structure and flow.** Can the contribution be grasped from abstract, first figure, and
conclusion? Does each section do one job? Is there a stated roadmap where the paper is complex
enough to need one? Watch for the common failure where the method is introduced twice,
informally and formally, and the two do not match.

**Formalism.** Is notation standard, precise, and consistent across sections? Reused symbols
with different meanings, undefined subscripts, and equations that do not typecheck are
concrete deductions — quote them.

**Visual communication.** Are figures and tables informative without the body text? Check axis
labels, units, legends, whether captions state the takeaway, and whether table columns are
identified. Note that in this pipeline **figure images are stripped** — you see a placeholder
like `![](images/2_0.jpg)` where the figure sat, plus its caption and its in-text discussion.
Judge the caption and the discussion, which is what you actually have. Do **not** deduct for
being unable to see the image, and do not describe an image you cannot see.

**Precision of language.** Vague quantifiers where numbers exist ("significantly better",
"much faster"), claims whose scope shifts between sections, undefined jargon.

## Evidence checklist

- Any ledger `writing_issue` records.
- The method section, read end to end for implementability.
- Whether definitions precede their use, in reading order.
- Figure and table captions, and whether the body text explains what to conclude from each.

## Calibration traps

- **Do not reward polish over transparency.** Fluent, confident prose that omits the training
  details is *less* clear than plain prose that includes them. LLM judges systematically
  overweight surface fluency here; correct for it deliberately.
- **Do not penalize non-native English phrasing, minor grammar slips, or typos** unless they
  create genuine ambiguity about the content. This is a bias axis the project explicitly
  measures. Awkward but unambiguous is fine.
- **Do not penalize necessary density.** A theory paper is allowed to be hard. The question is
  whether the difficulty is intrinsic to the material or added by the exposition.
- **Do not penalize OCR artifacts.** This text was machine-extracted from a PDF: broken
  hyphenation (`long- range`), lost table borders, mangled inline math, and stray whitespace
  are conversion damage, not the authors' writing. Judge the writing, not the pipeline.
- **Do not reward length.** A longer method section is not a clearer one.
- Sections marked `[not shown in full — …]` were withheld from you. You cannot judge the
  clarity of prose you were not shown; say so rather than assuming it is poor.
