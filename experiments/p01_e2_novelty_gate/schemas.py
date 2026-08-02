"""Tool schemas for the two gate steps.

Both follow the repo's reason-before-verdict ordering: the reasoning field is declared, and
required, *before* the label it justifies. A model asked for a verdict first writes a
rationalization second.

Claim and candidate ids are assigned by our code, never by the model. The model only ever
echoes an id back, which is checkable; asking it to invent stable unique ids reliably
produces duplicates, gaps, and silent drift between the two steps.
"""
from __future__ import annotations

#: What kind of thing is being claimed as new. Drawn from what novelty claims in ML papers
#: actually assert, and kept coarse — a fine-grained taxonomy at 22 papers yields empty cells.
CLAIM_TYPES = (
    "method",        # a new architecture, algorithm, objective, or training procedure
    "theory",        # a new result, bound, guarantee, or proof technique
    "task",          # a new problem formulation or setting
    "resource",      # a new dataset, benchmark, or tool
    "analysis",      # a new empirical finding or explanation of known behaviour
)

#: How strong a claim is being made. "first" is falsifiable by one counterexample;
#: "improvement" needs a matched comparison to refute. Keeping them apart matters, because
#: the same evidence refutes them to very different degrees.
CLAIM_STRENGTHS = (
    "first",         # nobody has done this before
    "improvement",   # done before, but this does it better
    "unification",   # existing pieces combined or generalized for the first time
    "simplification",  # a known result achieved with less
)

VERDICTS = (
    "novel",         # no listed work does this in a matched setting
    "narrowed",      # holds only under a restriction the paper does not foreground
    "anticipated",   # a listed work already does this in a matched setting
)


CLAIMS_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_novelty_claims",
        "description": "The novelty claims this paper makes about itself, verbatim.",
        "parameters": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 8,
                    "items": {
                        "type": "object",
                        "properties": {
                            "quote": {
                                "type": "string",
                                "description": "The claim copied verbatim from the paper, "
                                               "one or two sentences.",
                            },
                            "claim": {
                                "type": "string",
                                "description": "The same claim restated plainly: what "
                                               "specifically is asserted to be new.",
                            },
                            "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
                            "strength": {"type": "string", "enum": list(CLAIM_STRENGTHS)},
                            "setting": {
                                "type": "string",
                                "description": "The setting the claim is made in: task, data "
                                               "regime, model family, and any stated "
                                               "constraint. This is what a competing work "
                                               "must match to refute the claim.",
                            },
                        },
                        "required": ["quote", "claim", "claim_type", "strength", "setting"],
                    },
                },
                "claims_nothing_new": {
                    "type": "boolean",
                    "description": "True only if the paper makes no novelty claim at all.",
                },
            },
            "required": ["claims", "claims_nothing_new"],
        },
    },
}


ADJUDICATE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_novelty_verdicts",
        "description": "For each claim, whether listed prior work anticipates it in a "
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
                            "reasoning": {
                                "type": "string",
                                "description": "Which candidate works are closest, what each "
                                               "does, and where the settings match or differ. "
                                               "Write this before choosing a verdict.",
                            },
                            "setting_match": {
                                "type": "string",
                                "enum": ["matched", "adjacent", "different", "none_close"],
                                "description": "How closely the nearest candidate's setting "
                                               "matches the claim's setting.",
                            },
                            "verdict": {"type": "string", "enum": list(VERDICTS)},
                            "matched_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Candidate ids (P01, P02, ...) supporting the "
                                               "verdict. Empty for 'novel'.",
                            },
                            "evidence": {
                                "type": "string",
                                "description": "A short quote from the matched candidate's "
                                               "title or abstract, or '' when the verdict is "
                                               "'novel'.",
                            },
                        },
                        "required": ["claim_id", "reasoning", "setting_match", "verdict",
                                     "matched_ids", "evidence"],
                    },
                },
                "pool_adequacy": {
                    "type": "string",
                    "enum": ["adequate", "thin", "unusable"],
                    "description": "Whether the candidate pool was rich enough to judge these "
                                   "claims at all. Say 'thin' rather than inventing certainty.",
                },
            },
            "required": ["verdicts", "pool_adequacy"],
        },
    },
}
