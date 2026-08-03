"""Tool schemas for the two alignment judges.

These live here rather than in ``review_pipeline/infra/tools.py``: they are experiment
vocabulary, and the baseline should not grow a dependency on it.

Two schema conventions are inherited from the baseline and matter:

- **Reason before verdict.** Every schema puts the free-text justification *before* the
  label or category, so the model commits to an argument and the label follows from it,
  rather than being rationalized after the fact (``infra/tools.py`` does the same for
  scores).
- **Ids are assigned by our code, never the model.** Models produce duplicate and garbled
  identifiers; we number the issues ``I01…In`` ourselves and only ask the judge to echo
  them back, which turns a whole class of silent corruption into a detectable mismatch.
"""
from __future__ import annotations

#: DeepReviewer 2.0's eight-way issue taxonomy.
ISSUE_CATEGORIES = [
    "novelty",
    "soundness",
    "experiments",
    "clarity",
    "related_work",
    "ethics",
    "presentation",
    "other",
]

_CATEGORY_GUIDE = (
    "Exactly one category. "
    "novelty: the contribution is incremental, already known, or overclaimed. "
    "soundness: theory, proofs, method correctness, or claims not supported by the evidence shown. "
    "experiments: baselines, ablations, datasets, metrics, statistics, seeds, reproducibility. "
    "clarity: unclear writing, undefined notation, confusing argument or structure of the prose. "
    "related_work: missing, mischaracterised, or uncompared prior work. "
    "ethics: harm, consent, licensing, dual use, safety, or societal impact. "
    "presentation: figures, tables, formatting, typos, layout. "
    "other: anything that fits none of the above."
)

ISSUE_LIST_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_canonical_issues",
        "description": (
            "Submit the canonical, semantically de-duplicated list of concerns raised by the "
            "human reviewers of ONE paper, plus the praise points they credited. Merge concerns "
            "that different reviewers phrase differently into ONE issue and list every reviewer "
            "who raised it. You are transcribing the committee, not reviewing the paper: never "
            "invent a concern the reviewers did not raise, and never add your own judgment."
        ),
        "parameters": {
            "type": "object",
            "required": ["issues", "praise"],
            "properties": {
                "issues": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 40,
                    "items": {
                        "type": "object",
                        "required": ["statement", "detail", "severity", "category",
                                     "raised_by", "quotes"],
                        "properties": {
                            "statement": {
                                "type": "string",
                                "description": (
                                    "ONE sentence naming the concern, specific enough that another "
                                    "reviewer's text can be checked against it: name the section, "
                                    "table, baseline, claim, dataset, or assumption involved. No "
                                    "reviewer names, no hedging, no 'the reviewer says'."
                                ),
                            },
                            "detail": {
                                "type": "string",
                                "description": (
                                    "1-3 sentences making the concern checkable: what exactly is "
                                    "wrong or missing, and what the reviewer expected instead."
                                ),
                            },
                            "severity": {
                                "type": "string",
                                "enum": ["major", "minor"],
                                "description": (
                                    "major = the reviewer treats it as decision-relevant; it drives "
                                    "the rating or blocks acceptance. minor = a revision-time remark: "
                                    "typos, wording, a missing citation, a nice-to-have extra "
                                    "experiment."
                                ),
                            },
                            "category": {
                                "type": "string",
                                "enum": ISSUE_CATEGORIES,
                                "description": _CATEGORY_GUIDE,
                            },
                            "raised_by": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string"},
                                "description": (
                                    "Reviewer labels that raised this concern, e.g. [\"R1\",\"R3\"]. "
                                    "Use exactly the labels shown in the input."
                                ),
                            },
                            "quotes": {
                                "type": "array",
                                "minItems": 1,
                                "items": {
                                    "type": "object",
                                    "required": ["reviewer", "text"],
                                    "properties": {
                                        "reviewer": {"type": "string"},
                                        "text": {
                                            "type": "string",
                                            "description": (
                                                "A VERBATIM span copied character-for-character from "
                                                "that reviewer's text (roughly 20-300 characters). "
                                                "Never paraphrase, never join two separate places."
                                            ),
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
                "praise": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": 12,
                    "items": {
                        "type": "object",
                        "required": ["statement", "category", "raised_by"],
                        "properties": {
                            "statement": {
                                "type": "string",
                                "description": "ONE sentence naming a specific strength the reviewers credited.",
                            },
                            "category": {"type": "string", "enum": ISSUE_CATEGORIES},
                            "raised_by": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}

COVERAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_issue_coverage",
        "description": (
            "Judge, for EACH canonical issue, whether the candidate review covers the same "
            "concern. STRICT BINARY POLICY: label 1 ONLY when the candidate clearly raises the "
            "same concern with concrete semantic overlap. Label 0 when the issue is absent, too "
            "vague, or only weakly related — a partial or passing mention does NOT count unless "
            "the core concern is addressed. Judge using ONLY the issue description and the "
            "candidate review text: do not use outside knowledge about the paper, and do not "
            "reward a review for being generally well written. Return every issue_id exactly "
            "once, in the order given."
        ),
        "parameters": {
            "type": "object",
            "required": ["judgements", "overall_assessment"],
            "properties": {
                "judgements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["issue_id", "reason", "label", "evidence_span"],
                        "properties": {
                            "issue_id": {
                                "type": "string",
                                "description": "Exactly as given, e.g. \"I03\".",
                            },
                            "reason": {
                                "type": "string",
                                "description": (
                                    "1-2 sentences on what in the candidate review does or does not "
                                    "match the CORE concern. Write this before deciding the label, "
                                    "so the label follows from it."
                                ),
                            },
                            "label": {"type": "integer", "enum": [0, 1]},
                            "evidence_span": {
                                "type": "string",
                                "description": (
                                    "When label=1: a VERBATIM contiguous quote of roughly 15-400 "
                                    "characters copied character-for-character from the CANDIDATE "
                                    "REVIEW, carrying the matching concern. Do not paraphrase, do "
                                    "not stitch together two places, do not quote the issue text. "
                                    "When label=0: the empty string."
                                ),
                            },
                        },
                    },
                },
                "overall_assessment": {
                    "type": "string",
                    "description": (
                        "2-3 sentences: what the candidate covered well and what it systematically missed."
                    ),
                },
            },
        },
    },
}

EXTRA_ISSUE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_extra_issue_mapping",
        "description": (
            "For EACH concern raised by the candidate review (given as a labelled list A1, A2, …), "
            "decide whether it corresponds to one of the canonical human issues. Same strict "
            "policy as coverage: only a concrete semantic match counts; a vaguely adjacent topic "
            "does not. A concern with no match is 'extra' — the candidate raised something the "
            "human committee did not. Return every ai_item_id exactly once."
        ),
        "parameters": {
            "type": "object",
            "required": ["mappings"],
            "properties": {
                "mappings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["ai_item_id", "reason", "matched_issue_id", "extra_kind"],
                        "properties": {
                            "ai_item_id": {"type": "string"},
                            "reason": {
                                "type": "string",
                                "description": "1 sentence, written before deciding the match.",
                            },
                            "matched_issue_id": {
                                "type": "string",
                                "description": (
                                    "The canonical issue_id it matches, or the EMPTY STRING when it "
                                    "matches none."
                                ),
                            },
                            "extra_kind": {
                                "type": "string",
                                "enum": ["not_extra", "plausible_new_concern",
                                         "ungrounded_or_speculative", "generic_boilerplate"],
                                "description": (
                                    "Use \"not_extra\" whenever matched_issue_id is non-empty. "
                                    "Otherwise classify the unmatched concern: "
                                    "plausible_new_concern = specific and checkable against the "
                                    "paper; ungrounded_or_speculative = asserts something the paper "
                                    "does not support; generic_boilerplate = could be said about "
                                    "any paper."
                                ),
                            },
                        },
                    },
                },
            },
        },
    },
}

EXTRA_CLUSTER_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_extra_clusters",
        "description": (
            "Several candidate reviews of the SAME paper each raised concerns the human "
            "committee did not. Each concern is labelled E01, E02, … and tagged with the "
            "system that raised it. Group the labels that express the SAME underlying "
            "concern into one cluster, using the same strict standard as issue coverage: a "
            "shared topic is not a match, only the same specific concern is. Every label "
            "must appear in exactly one cluster; a concern only one system raised forms a "
            "cluster of one. Write a neutral canonical statement for each cluster; do not "
            "add concerns of your own and do not judge whether a concern is fair."
        ),
        "parameters": {
            "type": "object",
            "required": ["clusters"],
            "properties": {
                "clusters": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 60,
                    "items": {
                        "type": "object",
                        "required": ["members", "statement", "detail", "category"],
                        "properties": {
                            "members": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string"},
                                "description": (
                                    "The labels in this cluster, exactly as given, e.g. "
                                    "[\"E02\",\"E11\"]. Never invent a label."
                                ),
                            },
                            "statement": {
                                "type": "string",
                                "description": (
                                    "ONE sentence naming the shared concern, specific enough to be "
                                    "checked against the paper: name the section, table, baseline, "
                                    "claim, dataset, or assumption involved. Do not name the systems."
                                ),
                            },
                            "detail": {
                                "type": "string",
                                "description": "1-2 sentences on what exactly is missing or wrong.",
                            },
                            "category": {"type": "string", "enum": ISSUE_CATEGORIES,
                                         "description": _CATEGORY_GUIDE},
                        },
                    },
                },
            },
        },
    },
}

#: Bumped whenever a prompt or schema changes in a way that invalidates cached judgements.
PROMPT_VERSIONS = {"issues": "1", "coverage": "1", "reverse": "1", "extras": "1"}
