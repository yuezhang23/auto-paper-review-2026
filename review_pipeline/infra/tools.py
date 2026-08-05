"""
Centralised tool definitions for all OpenAI-compatible function-calling API calls
used throughout the review pipeline.
"""
from __future__ import annotations

# ── Dimension registry (shared with scorer.py) ────────────────────────────────
DIMENSIONS = [
    "originality",
    "importance_of_research_question",
    "claims_well_supported",
    "soundness_of_experiments",
    "clarity_of_writing",
    "value_to_research_community",
    "contextualization_relative_to_prior_work",
]

_DIMENSION_DESCRIPTIONS = {
    "originality": (
        "Originality & Technical Novelty — How novel and creative is the work? Does it "
        "introduce genuinely new ideas, methods, or perspectives rather than incremental "
        "improvements? Assess via:\n"
        "  • The \"Gap\" Analysis: Does the work introduce a fundamentally new mechanism "
        "(e.g., a novel objective function, architecture, or optimization strategy), or is "
        "it a \"delta\" improvement?\n"
        "  • Creative Synthesis: Does it bridge disparate fields (e.g., Information Theory "
        "and Diffusion Models) in a non-obvious way?\n"
        "  • Path-Clearing: Does it challenge established \"folk wisdom\" in the ML "
        "community with a fresh perspective?"
    ),
    "importance_of_research_question": (
        "Significance & Research Impact — How important is the problem being addressed? "
        "Would solving it have a significant impact on the field or downstream "
        "applications? Assess via:\n"
        "  • Problem Criticality: Does the research address a major bottleneck (e.g., "
        "inference latency, data efficiency, or alignment fragility)?\n"
        "  • Breadth of Utility: Are the findings specific to a niche task, or are they "
        "generalizable across different modalities (Vision, Language, Robotics)?\n"
        "  • Field Evolution: If the claims are true, would this work change how other "
        "researchers approach their projects next year?"
    ),
    "claims_well_supported": (
        "Empirical & Theoretical Grounding — Are the paper's claims backed by sufficient "
        "evidence, proofs, or experiments? Are limitations honestly acknowledged? "
        "Assess via:\n"
        "  • Claim-Evidence Alignment: Are the central claims directly supported by the "
        "data presented? (e.g., if a paper claims \"efficiency,\" is there a "
        "Flops-vs-Accuracy curve?)\n"
        "  • Theoretical Rigor: For theoretical papers, are the assumptions realistic? For "
        "empirical papers, is the intuition backed by formal analysis?\n"
        "  • Transparency: Are \"failure cases\" discussed with the same level of detail "
        "as the successes?"
    ),
    "soundness_of_experiments": (
        "Soundness & Reproducibility — Are experiments well-designed, reproducible, and "
        "statistically sound? Are baselines, ablations, and metrics appropriate? "
        "Assess via:\n"
        "  • Baseline Integrity: Are the baselines strong and properly tuned? (Avoidance "
        "of \"straw-man\" comparisons.)\n"
        "  • Statistical Significance: Are results reported with error bars, multiple "
        "seeds, and sensitivity analyses?\n"
        "  • Scaling Consistency: Does the method hold up as the model size or data volume "
        "increases, or does the advantage vanish at scale?"
    ),
    "clarity_of_writing": (
        "Exposition & Clarity — Is the paper well-written and well-organised? Are figures, "
        "tables, and notation clear and easy to follow? Assess via:\n"
        "  • Structure & Flow: Is the \"story\" of the paper logical? Can a reader grasp "
        "the main contribution just by looking at the Abstract, Figure 1, and the "
        "Conclusion?\n"
        "  • Formalism: Is the mathematical notation standard, precise, and consistent?\n"
        "  • Visual Communication: Are charts and tables designed to be informative at a "
        "glance, with clear axes, labels, and captions?"
    ),
    "value_to_research_community": (
        "Collaborative Value & Open Science — What practical or theoretical value does "
        "this work provide? Will it enable or accelerate future research or real-world "
        "applications? Assess via:\n"
        "  • Resource Contribution: Does the work provide a new, high-quality dataset, a "
        "refined benchmark, or a robust codebase?\n"
        "  • Heuristic Value: Does the paper provide \"lessons learned\" or negative "
        "results that save the community from future dead-ends?\n"
        "  • Ethics & Safety: Does the paper proactively address potential dual-use "
        "concerns or biases in its findings?"
    ),
    "contextualization_relative_to_prior_work": (
        "Contextualization & Literature Mastery — Does the paper accurately characterise "
        "and compare to relevant prior work? Is the related-work section comprehensive and "
        "fair? Assess via:\n"
        "  • Historical Accuracy: Does the paper correctly attribute ideas to their "
        "original sources, moving beyond just citing the most recent \"famous\" paper?\n"
        "  • Critical Comparison: Does the related work section explain how this work "
        "differs conceptually, rather than just listing 20 papers?\n"
        "  • Fairness: Does the paper acknowledge contemporaneous work and provide a "
        "neutral, objective comparison?"
    ),
}

# ── Shared 1–10 score-band interpretation ────────────────────────────────────
# Single source of truth for what each band of the integer 1–10 dimension score MEANS,
# phrased as paper quality on the dimension. It deliberately uses the SAME numeric bands as
# review_scoring.py's reviewer-sentiment guide so model scores and human-aligned scores are
# directly comparable. Injected into both scorer backends' system prompts.
SCORE_SCALE_GUIDE = (
    "Score interpretation (integer 1–10; pick the band the evidence supports for THIS "
    "dimension only):\n"
    "  9–10  Exceptional — a clear, standout strength on this dimension with essentially no "
    "weaknesses.\n"
    "  7–8   Strong — solid on this dimension with only minor reservations.\n"
    "  5–6   Borderline — mixed; non-trivial concerns roughly balance the merits (use 5 when "
    "there is too little evidence to judge, and say so).\n"
    "  3–4   Weak — substantive flaws on this dimension that outweigh the merits.\n"
    "  1–2   Severely deficient — this dimension is a critical failure of the paper."
)

# ── Stage 3: arXiv query generation ──────────────────────────────────────────
QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_search_queries",
        "description": (
            "Submit the generated arXiv search queries for the paper review pipeline. "
            "The most important bucket is method_queries: it must target the paper's "
            "core methodology so the retrieved related work is closest to the paper's "
            "actual approach."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "method_queries": {
                    "type": "array",
                    "description": (
                        "Queries targeting the paper's CORE METHODOLOGY/APPROACH — the "
                        "specific mechanism, algorithm, architecture, objective, or training "
                        "strategy it introduces — to find papers using the same or closely "
                        "related methods. Name the concrete technique(s), not generic terms."
                    ),
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 5,
                },
                "benchmark_queries": {
                    "type": "array",
                    "description": "Queries targeting benchmarks and baselines used or mentioned in the paper.",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 5,
                },
                "problem_queries": {
                    "type": "array",
                    "description": "Queries targeting papers that address the same problem or task.",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 5,
                },
                "technique_queries": {
                    "type": "array",
                    "description": "Queries targeting papers that use related techniques or methods.",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 5,
                },

            },
            "required": [
                "method_queries", "benchmark_queries", "problem_queries", "technique_queries",
            ],
        },
    },
}

# ── Stage 3a: paper profiling (question→answer dictionary) ───────────────────
# The profiler reads the paper's query-relevant sections, picks the 3-4 that cover the
# proposed idea, and answers a fixed set of questions about it. Its output grounds query
# generation (Stage 3b) in a structured understanding of the paper rather than raw text.
PAPER_PROFILE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_paper_profile",
        "description": (
            "Submit a structured profile of the target paper. First identify the 3-4 "
            "sections that best cover the paper's proposed idea, then answer each question "
            "grounded in those sections. Answers must be concrete and specific — name the "
            "actual problem, methods, and techniques, not generic descriptions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sections_used": {
                    "type": "array",
                    "description": (
                        "Titles of the 3-4 sections you grounded the answers on (the ones "
                        "that cover the proposed idea)."
                    ),
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 6,
                },
                "problem": {
                    "type": "string",
                    "description": "What is the core problem or research question the paper addresses?",
                },
                "prior_work": {
                    "type": "string",
                    "description": "What relevant work has already been done on this problem?",
                },
                "open_challenges": {
                    "type": "string",
                    "description": "What problems or challenges remain unsolved by prior work?",
                },
                "target_problems": {
                    "type": "string",
                    "description": "Which of these problems is the paper's proposed idea designed to solve?",
                },
                "methodology": {
                    "type": "string",
                    "description": (
                        "What methodology, framework, or methods does the paper use to solve "
                        "the target problems?"
                    ),
                },
            },
            "required": [
                "sections_used", "problem", "prior_work",
                "open_challenges", "target_problems", "methodology",
            ],
        },
    },
}

# ── Stage 3b: arXiv query generation from the paper profile ──────────────────
# One query bucket per profile question. methodology_queries + target_problem_queries are
# the priority buckets — they retrieve the work closest to the paper's actual approach.
PROFILE_QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_search_queries",
        "description": (
            "Submit arXiv search queries derived from the paper profile. The priority "
            "buckets are methodology_queries and target_problem_queries: they must name the "
            "paper's concrete technique(s) and the specific problem it solves so the "
            "retrieved related work is closest to the paper's actual approach."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "methodology_queries": {
                    "type": "array",
                    "description": (
                        "Queries targeting the paper's methodology/framework/methods — name "
                        "the concrete mechanism, algorithm, architecture, objective, or "
                        "training strategy, not generic terms."
                    ),
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "target_problem_queries": {
                    "type": "array",
                    "description": "Queries targeting papers that address the specific problem the paper solves.",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "prior_work_queries": {
                    "type": "array",
                    "description": "Queries targeting the prior work the paper builds on or compares against.",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "problem_queries": {
                    "type": "array",
                    "description": "Queries targeting the broader problem area / task the paper is situated in.",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "challenge_queries": {
                    "type": "array",
                    "description": "Queries targeting the open challenges the paper aims to overcome.",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
            },
            "required": [
                "methodology_queries", "target_problem_queries", "prior_work_queries",
                "problem_queries", "challenge_queries",
            ],
        },
    },
}

# ── Stage 6: relevance scoring ────────────────────────────────────────────────
RELEVANCE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_relevance_scores",
        "description": "Submit relevance scores for each candidate paper.",
        "parameters": {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "arxiv_id": {"type": "string"},
                            "relevance_score": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                                "description": "1=unrelated, 10=directly comparable / must-cite",
                            },
                            "relevance_reason": {
                                "type": "string",
                                "description": "One sentence explaining the relationship.",
                            },
                            "relationship_type": {
                                "type": "string",
                                "enum": ["baseline", "competitor", "technique", "related"],
                            },
                        },
                        "required": [
                            "arxiv_id",
                            "relevance_score",
                            "relevance_reason",
                            "relationship_type",
                        ],
                    },
                },
            },
            "required": ["scores"],
        },
    },
}

# ── Stage 7: summarization planning ──────────────────────────────────────────
PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_summarization_plan",
        "description": "Submit the summarization plan for each related paper.",
        "parameters": {
            "type": "object",
            "properties": {
                "plans": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "arxiv_id": {"type": "string"},
                            "method": {
                                "type": "string",
                                "enum": ["abstract_only", "full_text"],
                            },
                            "focus_areas": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "For full_text papers: list specific aspects to focus on.",
                            },
                        },
                        "required": ["arxiv_id", "method", "focus_areas"],
                    },
                },
            },
            "required": ["plans"],
        },
    },
}

# ── Stage 9a: ICLR-style peer review ─────────────────────────────────────────
REVIEW_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_review",
        "description": "Submit the completed ICLR peer review.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "3-5 sentence summary of the paper's main contributions and approach.",
                },
                "strengths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of specific strengths (3-6 items).",
                    "minItems": 2,
                },
                "weaknesses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of specific weaknesses or concerns (3-6 items).",
                    "minItems": 2,
                },
                "questions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific questions for the authors to address (2-5 items).",
                    "minItems": 1,
                },
                "limitations_and_societal_impact": {
                    "type": "string",
                    "description": "Assessment of limitations acknowledged by the authors and potential societal impact.",
                },
                "rating": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Overall rating: 1=Strong Reject, 5=Borderline Accept, 8=Strong Accept, 10=Outstanding.",
                },
                "confidence": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "Reviewer confidence: 1=educated guess, 5=absolutely certain.",
                },
                "ethics_flag": {
                    "type": "boolean",
                    "description": "True if the paper raises significant ethical concerns requiring committee review.",
                },
            },
            "required": [
                "summary", "strengths", "weaknesses", "questions",
                "limitations_and_societal_impact", "rating", "confidence", "ethics_flag",
            ],
        },
    },
}

# ── Stage 9b: dimensional quality scoring ────────────────────────────────────
# Per-dimension schema is a NESTED object whose `rationale` field is declared
# (and emitted) BEFORE `score`. This enforces "reason before score" at the
# decoder level — the integer cannot be produced until the rationale tokens
# have been generated. Without this, the model commits to a number first and
# rationalises after, which defeats the design.
# ── Stage 9b Pass A: the evidence ledger ─────────────────────────────────────
# Each record pins ONE reviewable fact to a verbatim span, so the span can be checked
# against the paper with modules/shared/textmatch before any judgment reads it.
_LEDGER_KINDS = (
    "claim", "novelty_statement", "prior_work_positioning", "result", "baseline",
    "dataset", "ablation", "limitation", "assumption", "resource", "ethics",
    "writing_issue", "absence",
)

EVIDENCE_LEDGER_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_evidence_records",
        "description": (
            "Submit evidence records for the paper excerpt provided. Each record pins ONE "
            "reviewable fact to a VERBATIM quote copied character-for-character from the "
            "excerpt — do not paraphrase, do not fix typos, do not close up hyphenation. "
            "Emit `quote` BEFORE `note`: copy the span first, interpret it second. "
            "Do NOT judge, score or rate the paper — you are building the evidence base a "
            "reviewer will reason over afterwards. A fact you cannot quote is admissible "
            "only as kind='absence', which needs no quote but must be something you "
            "actually checked for."
        ),
        "parameters": {
            "type": "object",
            "required": ["records"],
            "properties": {
                "records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["section", "quote", "note", "kind", "dimensions",
                                     "polarity"],
                        "properties": {
                            "section": {
                                "type": "string",
                                "description": (
                                    "Section heading exactly as given above the excerpt, or "
                                    "'(whole paper)' when kind='absence'."
                                ),
                            },
                            "quote": {
                                "type": "string",
                                "description": (
                                    "Verbatim span of 10-400 characters, copied exactly from "
                                    "the excerpt. Empty string ONLY when kind='absence'."
                                ),
                            },
                            "note": {
                                "type": "string",
                                "description": (
                                    "One neutral sentence on what this span establishes. No "
                                    "praise, no criticism, no score."
                                ),
                            },
                            "kind": {"type": "string", "enum": list(_LEDGER_KINDS)},
                            "dimensions": {
                                "type": "array",
                                "items": {"type": "string", "enum": list(DIMENSIONS)},
                                "description": (
                                    "Which quality dimensions a reviewer would weigh this "
                                    "under. One to four of them."
                                ),
                            },
                            "polarity": {
                                "type": "string",
                                "enum": ["supports", "undercuts", "neutral"],
                                "description": (
                                    "Whether this is, on its face, favourable to the paper, "
                                    "unfavourable, or merely descriptive."
                                ),
                            },
                        },
                    },
                },
            },
        },
    },
}


# ── Stage 9b Pass B: the requested dimensions, each citing the ledger ─────────
# Same reason-before-score ordering as SCORE_TOOL, extended by one stage: the evidence
# ids come before the rationale that reads them, which comes before the number.

def _grounded_dimension_schema(dim: str) -> dict:
    return {
        "type": "object",
        "description": _DIMENSION_DESCRIPTIONS[dim],
        "required": ["cited_record_ids", "rationale", "score"],
        "properties": {
            "cited_record_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Ledger ids (e.g. 'E007') this judgment rests on, strongest first. "
                    "At most 8."
                ),
            },
            "rationale": {
                "type": "string",
                "description": (
                    "2-4 sentences, written BEFORE choosing the score. Each substantive "
                    "assertion must trace to a cited id; refer to them inline as [E007]."
                ),
            },
            "score": {"type": "integer", "minimum": 1, "maximum": 10},
        },
    }


def grounded_score_tool(dimensions: list[str] | tuple[str, ...] | None = None) -> dict:
    """The Pass B tool schema, restricted to ``dimensions`` (default: all 7).

    Built per call rather than defined once because Stage 9b can be asked for a single
    dimension. Listing all 7 as ``required`` when only one was requested makes the model
    invent the other six — the schema is the strongest instruction in the request, so it has
    to agree with what was actually asked for.
    """
    dims = list(dimensions) if dimensions else list(DIMENSIONS)
    unknown = [d for d in dims if d not in DIMENSIONS]
    if unknown:
        raise ValueError(f"unknown dimension(s) {unknown}; expected from {list(DIMENSIONS)}")
    listed = ", ".join(dims)
    scope = (
        f"all {len(DIMENSIONS)} dimensions" if len(dims) == len(DIMENSIONS)
        else f"exactly these {len(dims)} dimension(s): {listed}"
    )
    return {
        "type": "function",
        "function": {
            "name": "submit_grounded_scores",
            "description": (
                f"Submit quality scores for {scope}. Emit no other dimension. For EVERY "
                "dimension emit the fields in the declared order: first `cited_record_ids` — "
                "the evidence ledger ids you are relying on — then the `rationale` that reads "
                "them, then the `score` the rationale implies. Every id must already appear in "
                "the ledger; never invent one. If the ledger carries no evidence bearing on a "
                "dimension, return an empty list and say so in the rationale rather than "
                "manufacturing a citation."
            ),
            "parameters": {
                "type": "object",
                "required": dims,
                "properties": {dim: _grounded_dimension_schema(dim) for dim in dims},
            },
        },
    }


#: All-7 schema, kept as a module constant for callers that predate the subset support.
GROUNDED_SCORE_TOOL = grounded_score_tool()


SCORE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_dimension_scores",
        "description": (
            "Submit quality scores for the paper across 7 evaluation dimensions. "
            "For every dimension, emit the `rationale` field BEFORE the `score` "
            "field — the integer score must be a conclusion of the rationale you "
            "just wrote, not a number picked first and justified after. "
            "Scores are integers from 1 (very poor) to 10 (excellent)."
        ),
        "parameters": {
            "type": "object",
            "required": list(DIMENSIONS),
            "properties": {
                dim: {
                    "type": "object",
                    "description": _DIMENSION_DESCRIPTIONS[dim],
                    "required": ["rationale", "score"],
                    "properties": {
                        "rationale": {
                            "type": "string",
                            "description": (
                                "2–4 sentence evidence-grounded justification, "
                                "written BEFORE choosing this dimension's score. "
                                "Cite specific sections, figures, claims, or "
                                "baselines from the paper."
                            ),
                        },
                        "score": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10,
                            "description": (
                                "Integer 1–10 that follows from the rationale "
                                "above. Do not anchor on a number — let the "
                                "rationale you just wrote determine it."
                            ),
                        },
                    },
                }
                for dim in DIMENSIONS
            },
        },
    },
}

# ── Stage 9b (DeepSeek/langgraph variant): single-dimension scoring ──────────
# scorer_deepseek.py scores ONE dimension per LLM call (one langgraph node per
# dimension), so it needs a single-dimension function whose `rationale` is declared
# BEFORE `score` — same "reason before score" decoder trick as SCORE_TOOL, but for
# one dimension at a time. The dimension being scored is fixed by the system prompt.
DIMENSION_SCORE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_score",
        "description": (
            "Record your FINAL rationale and integer score (1-10) for the ONE dimension "
            "named in the system prompt. Emit the `rationale` field BEFORE the `score` "
            "field — the integer must be a conclusion of the rationale you just wrote, not "
            "a number picked first and justified after. Call this exactly once."
        ),
        "parameters": {
            "type": "object",
            "required": ["rationale", "score"],
            "properties": {
                "rationale": {
                    "type": "string",
                    "description": (
                        "2–4 sentence evidence-grounded justification, written BEFORE "
                        "choosing the score. Cite specific sections, figures, claims, or "
                        "baselines from the paper."
                    ),
                },
                "score": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": (
                        "Integer 1–10 that follows from the rationale above. Do not anchor "
                        "on a number — let the rationale you just wrote determine it."
                    ),
                },
            },
        },
    },
}

# ── Stage 9b helper: per-section reading strategy ────────────────────────────
# Column headers of the section × dimension matrix in selection_strategy.md, in the SAME
# order as DIMENSIONS. This is the single source of truth that ties the human-readable
# table columns to the canonical dimension keys (used to parse AND to append rows).
SELECTION_DIMENSION_COLUMNS = [
    "Originality",
    "Research Importance",
    "Claims Supported",
    "Experiment Soundness",
    "Clarity",
    "Value to Community",
    "Prior Work Context",
]
assert len(SELECTION_DIMENSION_COLUMNS) == len(DIMENSIONS)

# Function schema for scoring how important an UNKNOWN paper section (one not yet in
# selection_strategy.md) is to each dimension. The decoder must return, per section, one
# integer per dimension following the rule below. scorer.section_control calls this once for
# all unknown sections, then appends the results back into the table.
_IMPORTANCE_RULE = (
    "0 = the section's RAW full text is required (its detail is critical for this dimension); "
    "1 = a SUMMARY preserves the key information needed for this dimension; "
    "2 = OMIT (the section is of little significance to this dimension)."
)

SECTION_IMPORTANCE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_section_importance",
        "description": (
            "Submit, for each given paper section, how its content should be presented to a "
            "reviewer evaluating each of the 7 quality dimensions. For every dimension emit "
            f"exactly one integer: {_IMPORTANCE_RULE}"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "selections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section": {
                                "type": "string",
                                "description": "The section title exactly as provided.",
                            },
                            **{
                                dim: {
                                    "type": "integer",
                                    "enum": [0, 1, 2],
                                    "description": f"{_DIMENSION_DESCRIPTIONS[dim].splitlines()[0]} — {_IMPORTANCE_RULE}",
                                }
                                for dim in DIMENSIONS
                            },
                        },
                        "required": ["section", *DIMENSIONS],
                    },
                },
            },
            "required": ["selections"],
        },
    },
}

# ── Convenience list of all tools ────────────────────────────────────────────
ALL_TOOLS = [QUERY_TOOL, RELEVANCE_TOOL, PLAN_TOOL, REVIEW_TOOL, SCORE_TOOL]