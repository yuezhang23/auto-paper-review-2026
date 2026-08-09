"""
The function-calling schemas, and the canonical dimension registry they are built on.

One source of truth for three things every scoring path injects rather than restates: the 7
``DIMENSIONS``, their ``DIMENSION_DESCRIPTIONS``, and the 1–10 ``SCORE_SCALE_GUIDE``. The
schemas below are the two scoring calls — the evidence ledger (Pass A) and the grounded score
(Pass B). The retrieval/review schemas that used to live here went with the pipeline.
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

DIMENSION_DESCRIPTIONS = {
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

# ── Pass A: the evidence ledger ─────────────────────────────────────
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


# ── Pass B: the requested dimensions, each citing the ledger ─────────
# Same reason-before-score ordering as SCORE_TOOL, extended by one stage: the evidence
# ids come before the rationale that reads them, which comes before the number.

def _grounded_dimension_schema(dim: str) -> dict:
    return {
        "type": "object",
        "description": DIMENSION_DESCRIPTIONS[dim],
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

    Built per call rather than defined once because The scorer can be asked for a single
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
