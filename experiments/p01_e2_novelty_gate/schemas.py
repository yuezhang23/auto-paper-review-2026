"""Tool schemas for the three gate steps, following DeepReviewer 2.0's released contract.

See `REFERENCE.md` for the quoted source of every constraint encoded here. The three that
matter most, because getting them wrong changes the answer rather than the presentation:

- **At most 3 claims**, and performance-only claims are excluded. "We improve accuracy by 4
  points" is not a novelty claim; admitting it inflates the denominator with claims no prior
  work can meaningfully anticipate.
- **Comparability is three explicit criteria** — same task, same dataset/benchmark, same
  primary metric — not one fuzzy similarity judgement. Each is ``yes``/``no``/``unknown``
  rather than a boolean, because we show the judge abstracts and an abstract usually does not
  name its benchmark. Collapsing "cannot tell" into "no" made every candidate fail the gate
  and every claim come back ``unclear``; see the deviation note in ``REFERENCE.md``.
- **`unclear` is mandatory when evidence is insufficient**, and `supported` is unavailable
  unless the evidence gate is met. The schema enforces the ordering that makes this possible:
  the model states what it found and whether the settings matched *before* it may name a tag.

Claim and candidate ids are assigned by our code, never by the model. The model only echoes
an id back, which is checkable; asking it to invent stable unique ids reliably produces
duplicates, gaps, and drift between steps.
"""
from __future__ import annotations

#: What kind of thing is being claimed as new. Coarse on purpose — a fine-grained taxonomy
#: at 22 papers yields empty cells.
CLAIM_TYPES = (
    "method",        # a new architecture, algorithm, objective, or training procedure
    "theory",        # a new result, bound, guarantee, or proof technique
    "task",          # a new problem formulation or setting
    "resource",      # a new dataset, benchmark, or tool
    "analysis",      # a new empirical finding or explanation of known behaviour
)

#: How strong a claim is. "first" is falsifiable by one counterexample; "improvement" needs
#: a matched comparison to refute. The same evidence refutes them to very different degrees.
CLAIM_STRENGTHS = ("first", "improvement", "unification", "simplification")

#: DeepReviewer 2.0's four conservative novelty tags, verbatim from the released prompt.
VERDICTS = ("supported", "partially_overlapping", "substantially_overlapped", "unclear")

#: The tags that count as the judge having reached a decision. `unclear` is a real outcome —
#: it just is not a decision about the claim, so it stays out of the support denominator.
DECIDED = ("supported", "partially_overlapping", "substantially_overlapped")

CONFIDENCE = ("high", "medium", "low")


SETTING_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_experimental_setting",
        "description": "The task, data and metrics this paper evaluates itself on, and the "
                       "prior systems it compares against.",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task definition in one sentence: what goes in, what "
                                   "comes out, under what conditions. This is the first of "
                                   "three comparability criteria, so be specific.",
                },
                "datasets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Datasets or benchmarks the paper reports results on, by "
                                   "their published names.",
                },
                "primary_metric": {
                    "type": "string",
                    "description": "The single metric the paper's headline claim rests on.",
                },
                "other_metrics": {"type": "array", "items": {"type": "string"}},
                "baselines": {
                    "type": "array",
                    "description": "Prior systems the paper runs against — the works whose "
                                   "numbers appear in its comparison tables. Name each as "
                                   "the paper does.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "The system or method name, e.g. 'GPT-4o', "
                                               "'MovieDreamer', 'the n-gram baseline'.",
                            },
                            "citation": {
                                "type": "string",
                                "description": "The citation as it appears inline, e.g. "
                                               "'(Weng et al., 2026)' or '[12]'. Empty if "
                                               "the paper names no citation for it.",
                            },
                            "role": {
                                "type": "string",
                                "enum": ["compared_against", "ablation_of_ours",
                                         "cited_for_context"],
                                "description": "'compared_against' only when the paper "
                                               "reports its numbers next to its own.",
                            },
                        },
                        "required": ["name", "citation", "role"],
                    },
                },
                "evidence_quote": {
                    "type": "string",
                    "description": "A verbatim sentence from the paper naming the datasets "
                                   "or the comparison, so this extraction is checkable.",
                },
            },
            "required": ["task", "datasets", "primary_metric", "other_metrics", "baselines",
                         "evidence_quote"],
        },
    },
}


CLAIMS_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_novelty_claims",
        "description": "The 1-3 novelty claims this paper makes about itself, verbatim.",
        "parameters": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "minItems": 1,
                    # DeepReviewer's released prompt caps this at 3. More than that and the
                    # list stops being the paper's contribution and becomes a summary.
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "properties": {
                            "quote": {
                                "type": "string",
                                "description": "The claim copied verbatim from the paper, "
                                               "one or two sentences.",
                            },
                            "source_hint": {
                                "type": "string",
                                "description": "Where it came from: 'Abstract', "
                                               "'Introduction ¶3', 'Conclusion', 'Title'.",
                            },
                            "claim": {
                                "type": "string",
                                "description": "The claim restated plainly: what "
                                               "specifically is asserted to be new.",
                            },
                            "core_mechanism": {
                                "type": "string",
                                "description": "The mechanism that does the work — the thing "
                                               "another paper would have to also do for the "
                                               "claim to be anticipated. This is what gets "
                                               "compared, so state it concretely.",
                            },
                            "claimed_gain": {
                                "type": "string",
                                "description": "What the mechanism is claimed to buy.",
                            },
                            "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
                            "strength": {"type": "string", "enum": list(CLAIM_STRENGTHS)},
                            "setting": {
                                "type": "string",
                                "description": "Task, data regime, model family and any "
                                               "stated constraint. A competing work must "
                                               "match this to refute the claim.",
                            },
                        },
                        "required": ["quote", "source_hint", "claim", "core_mechanism",
                                     "claimed_gain", "claim_type", "strength", "setting"],
                    },
                },
                "excluded_performance_only": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Claims deliberately left out because they assert only a "
                                   "performance gain with no conceptual intervention. "
                                   "Recorded so the exclusion is auditable, not silent.",
                },
                "claims_nothing_new": {
                    "type": "boolean",
                    "description": "True only if the paper makes no novelty claim at all.",
                },
            },
            "required": ["claims", "excluded_performance_only", "claims_nothing_new"],
        },
    },
}


#: One candidate weighed against one claim. Comparability is decided field by field before a
#: verdict exists, which is what stops "feels similar" from becoming "anticipated".
_COMPARISON = {
    "type": "object",
    "properties": {
        "candidate_id": {
            "type": "string",
            "description": "The candidate id exactly as given (P01, P02, ...).",
        },
        "candidate_quote": {
            "type": "string",
            "description": "Verbatim from that candidate's title or abstract — the sentence "
                           "that shows what it does. This is the other half of the "
                           "confrontation and must be copied, not summarized.",
        },
        "does_what": {
            "type": "string",
            "description": "What this candidate's mechanism is, in your own words.",
        },
        "task_match": {
            "type": "string", "enum": ["yes", "no", "unknown"],
            "description": "Same task definition as the target's claim?",
        },
        "dataset_match": {
            "type": "string", "enum": ["yes", "no", "unknown"],
            "description": "Same dataset or benchmark? Answer 'unknown' when the candidate's "
                           "abstract does not say which data it used — that is the common "
                           "case and it is not the same as a mismatch. Answer 'no' only when "
                           "you can see it used different data.",
        },
        "metric_match": {
            "type": "string", "enum": ["yes", "no", "unknown"],
            "description": "Same primary evaluation metric? 'unknown' when the abstract does "
                           "not say; 'no' only when you can see it measured something else.",
        },
        "covers_core_mechanism": {
            "type": "boolean",
            "description": "Does it do the same core mechanism the claim rests on?",
        },
    },
    "required": ["candidate_id", "candidate_quote", "does_what", "task_match",
                 "dataset_match", "metric_match", "covers_core_mechanism"],
}


ADJUDICATE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_novelty_verdicts",
        "description": "For each claim, whether listed prior work anticipates it under a "
                       "matched setting.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdicts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim_id": {
                                "type": "string",
                                "description": "The claim id exactly as given (C01, C02, ...).",
                            },
                            "comparisons": {
                                "type": "array",
                                # Three is enough to establish or refute overlap, and the
                                # fourth pushed the response past its token budget.
                                "maxItems": 3,
                                "description": "The closest candidates, weighed one by one. "
                                               "Empty when nothing in the pool is close — "
                                               "which forces 'unclear', not 'supported'.",
                                "items": _COMPARISON,
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Why the comparisons above lead to your tag. "
                                               "Written before the tag, and referring to the "
                                               "candidates by id.",
                            },
                            "verdict": {"type": "string", "enum": list(VERDICTS)},
                            "residual_novelty": {
                                "type": "string",
                                "description": "For 'partially_overlapping', the axis on "
                                               "which the claim still stands. Required for "
                                               "that tag; empty otherwise.",
                            },
                            "confidence": {"type": "string", "enum": list(CONFIDENCE)},
                            "required_repositioning": {
                                "type": "string",
                                "description": "For an overlapping verdict: how the authors "
                                               "should narrow the claim — scope bound, "
                                               "differentiation axis, and revised wording. "
                                               "Empty when the claim stands.",
                            },
                        },
                        "required": ["claim_id", "comparisons", "reasoning", "verdict",
                                     "residual_novelty", "confidence",
                                     "required_repositioning"],
                    },
                },
                "background_only": {
                    "type": "array",
                    "description": "Candidates that are topically related but failed the "
                                   "comparability gate. Recorded as context, never counted "
                                   "as overlap evidence.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "candidate_id": {"type": "string"},
                            "why_not_comparable": {"type": "string"},
                        },
                        "required": ["candidate_id", "why_not_comparable"],
                    },
                },
                "pool_adequacy": {
                    "type": "string",
                    "enum": ["adequate", "thin", "unusable"],
                    "description": "Was the candidate pool rich enough to judge these claims "
                                   "at all? Say 'thin' rather than inventing certainty.",
                },
            },
            "required": ["verdicts", "background_only", "pool_adequacy"],
        },
    },
}
