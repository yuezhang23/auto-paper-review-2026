"""The gold-set vocabularies, the mining tool schema, and the record shapes.

Every enumerated vocabulary is defined once here and `#:`-commented, following
``experiments/p01_e2_novelty_gate/schemas.py``. Two disciplines are carried over from it because
both were learned by getting them wrong:

1. **Ids are assigned by our code, never by the model.** The miner returns arguments and
   referents in list order; we number them ``A01``/``G01``. A model asked to mint ids will
   produce duplicates, skip numbers, and reference ids it never defined — and then a validator
   cannot tell a real cross-reference from a hallucinated one.
2. **The model states a *type*; our code derives the *role*.** A model asked "is this a retrieval
   target?" will answer to please the question. Asked "is this a paper, a benchmark, or a
   research area?" it answers a question about the world. :data:`ROLE_BY_TYPE` does the rest,
   which is why the role can be trusted and why a test asserts it is never read from model output.

The third discipline is this package's own, forced by the data. A reviewer's novelty argument
carries referents of genuinely different kinds — paper 532's reviewer named *ListNet*, *ListMLE*
and *RocketQA* (papers) in the same breath as *BEIR* and *MTEB* (benchmarks). Scoring retrieval
recall over all five would put two items in the denominator that no retriever could ever "find",
because they are not papers being claimed as prior art. Hence :data:`ROLE_BY_TYPE`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ── what a reviewer's referent can be ─────────────────────────────────────────────

#: The kinds of thing a reviewer names when arguing about novelty. The model picks one of these
#: per referent; it is never asked what to *do* with it.
REFERENT_TYPES: tuple[str, ...] = (
    "prior_paper",           # "similar to Chen et al. 2024", "this is just LoZO"
    "dataset_or_benchmark",  # "only evaluated on BEIR", "MTEB already covers this"
    "metric",                # "nDCG@10 is the wrong measure here"
    "model_or_toolkit",      # "GPT-4o", "PyTorch" — named, but not a prior-art claim
    "research_area",         # "well studied in the meta-learning literature"
    "none",                  # a bare "the contribution feels incremental"
)

#: What each type is *for*. Derived by our code from the type — never supplied by the model.
#:
#: - ``retrieval_target``: enters the recall denominator. Only papers can.
#: - ``comparability_input``: feeds the adjudicator's matched-setting gate (task / dataset /
#:   metric). Real evidence, but scoring recall over it would be a category error.
#: - ``context_only``: recorded so the argument is faithfully represented, scored nowhere.
ROLE_BY_TYPE: dict[str, str] = {
    "prior_paper": "retrieval_target",
    "dataset_or_benchmark": "comparability_input",
    "metric": "comparability_input",
    "model_or_toolkit": "context_only",
    "research_area": "context_only",
    "none": "context_only",
}

ROLES: tuple[str, ...] = ("retrieval_target", "comparability_input", "context_only")


def role_for(referent_type: str) -> str:
    """The role of a referent type. Unknown types degrade to ``context_only``.

    Degrading rather than raising is deliberate: a model that invents a seventh type should cost
    us one unscored referent, not a crashed mining run over 300 papers. The miner's validator
    counts the occurrence so an invented type is visible rather than absorbed.
    """
    return ROLE_BY_TYPE.get(referent_type, "context_only")


# ── what a reviewer's argument is ─────────────────────────────────────────────────

#: Which way the argument cuts. ``strength`` is why the accept side is minable at all: 129 of the
#: 145 accepted papers use novelty language, and a reviewer praising novelty is evidence about
#: novelty just as much as one attacking it.
POLARITIES: tuple[str, ...] = ("objection", "strength", "neutral_mention")

#: The shape of a novelty argument. ``incremental_composition`` is separate from
#: ``similar_to_existing`` because "this is just X plus Y" needs *two* referents and is scored
#: conjunctively — partial credit there would misrepresent what the reviewer claimed.
CONCERN_TYPES: tuple[str, ...] = (
    "lack_of_novelty",           # incremental, no specific prior work named
    "similar_to_existing",       # anticipated by a named work
    "incremental_composition",   # "just X plus Y"
    "missing_comparison",        # should have compared against a named work
    "novelty_praised",           # the positive direction
)

# ── how a paper is stratified ─────────────────────────────────────────────────────

#: The six strata. ``NEG_OVERRULED`` is the most informative cell in the corpus: the committee
#: heard a novelty objection and accepted anyway, so a system that flags overlap there is
#: agreeing with a reviewer who lost the argument. Pooling it with ``NEG_DECISIVE`` would hide
#: that distinction entirely.
STRATA: tuple[str, ...] = (
    "NEG_DECISIVE",
    "NEG_CONTRIBUTING",
    "NEG_OVERRULED",
    "POS_STRENGTH",
    "CTRL_REJECT",
    "CTRL_ACCEPT",
)

#: Strata that carry a novelty objection — the positive class for discrimination metrics.
NEGATIVE_STRATA: frozenset[str] = frozenset({"NEG_DECISIVE", "NEG_CONTRIBUTING", "NEG_OVERRULED"})
CONTROL_STRATA: frozenset[str] = frozenset({"CTRL_REJECT", "CTRL_ACCEPT"})

#: How many distinct reviewers raised it. **Stratified, never weighted** — weighting bakes a
#: prior into the metric and makes it un-auditable. The primary label set is ``plural``; ``solo``
#: is reported beside it, never inside it, because this repo already measured that 173 of 334
#: committee issues came from exactly one reviewer.
CONSENSUS_TIERS: tuple[str, ...] = ("none", "solo", "plural", "majority")

#: Whether the objection plausibly drove the outcome. Computed from the within-paper contrast
#: between objecting and non-objecting reviewers, never from a hand-set threshold.
DECISIVENESS_TIERS: tuple[str, ...] = (
    "decisive", "contributing", "overruled", "raised_only", "not_applicable",
)

# ── where a gold work sits relative to the target paper ───────────────────────────

#: The three-way citation split, and the reason it is three-way rather than two.
#:
#: Paper 505's reviewer wrote "major ideas are also present in FineFilter, SCMRAG, and SIM-RAG.
#: Authors need to cite these works." Its markdown mentions FineFilter 10 times — in an appendix
#: section added *in response*, containing "In the revised version, we will explicitly
#: acknowledge them as concurrent work." The paper text already holds the answer.
#:
#: - ``named_in_body``  — the paper discusses the gold by name. Retrieval is **void**: the answer
#:   is in the input. Quarantined from every recall denominator and reported separately.
#: - ``cited_only``     — in the bibliography, not discussed. A *contextualization* failure.
#:   Retrieval here is nearly free, so it measures bibliography parsing, not novelty search.
#: - ``absent``         — nowhere in the paper. A **genuine scoop**, and the only stratum that
#:   measures what this system adds. Measured: 1 of 13 id-carrying golds appears in its own
#:   target's references, which caps the citation-only pool near 8% recall.
#: - ``unknown``        — no parseable reference block. A real bucket, reported, never folded
#:   into ``absent``: a reference the converter mangled would otherwise inflate the one stratum
#:   we care most about.
CITATION_STATUS: tuple[str, ...] = ("named_in_body", "cited_only", "absent", "unknown")

#: Whether a gold work could have anticipated the target at all. Reviewers write months after
#: submission and sometimes name work that postdates it; counting that would score the retriever
#: on returning something it is correctly forbidden to return. Leakage in the *oracle* is worse
#: than in the pool, because it is unfalsifiable from outside.
TEMPORAL_STATUS: tuple[str, ...] = ("eligible", "concurrent", "unknown")

#: How good the paper's bibliography is, which bounds how much the citation split can mean.
REFERENCE_QUALITY: tuple[str, ...] = ("good", "thin", "absent")

# ── entity resolution ─────────────────────────────────────────────────────────────

#: Resolution outcomes. ``conflict`` exists because an unverified LLM-supplied arXiv id is worse
#: than no id: it points recall confidently at the wrong paper and the miss is invisible.
RESOLUTION_STATUS: tuple[str, ...] = ("resolved", "ambiguous", "conflict", "unresolved")

#: How a name was resolved, most trustworthy first. ``matches_name`` appears only as a
#: *verifier*: probed against the real golds it resolves ``LoZO``, ``SubZero``, ``FineFilter`` and
#: even ``TSDiff`` → *…Time Series…Diffusion*, but it cannot resolve ``ListNet`` → *Learning to
#: Rank: From Pairwise Approach to Listwise Approach*, because the name is nowhere in the title.
#: Search finds the candidate; the matcher confirms it.
RESOLUTION_METHODS: tuple[str, ...] = (
    "human_override",
    # An identifier the reviewer *linked*, extracted by regex from their own text and cashed in
    # against the issuing authority (arXiv, doi.org, the ACL Anthology). Above
    # ``arxiv_id_verified`` because that one is an id the *model* said the reviewer wrote, and a
    # link parsed out of the literal text is strictly more trustworthy than a model's report of it.
    "url_id_verified",
    "arxiv_id_verified",
    "title_search",
    "name_search_verified",
    "target_bibliography",
    "none",
)

RESOLUTION_CONFIDENCE: tuple[str, ...] = ("high", "medium", "low", "none")

#: Why a name did not resolve. Every unresolved target lands in exactly one of these and appears
#: in the audit file — a silent drop would let a resolver improve its apparent recall by quietly
#: shrinking the denominator it is measured over.
UNRESOLVED_REASONS: tuple[str, ...] = (
    "no_referent",
    "too_short",
    "no_search_hit",
    "ambiguous_multiple",
    "id_title_conflict",
    "network_unavailable",
    "not_attempted",
    #: A linked identifier was found and the issuing authority did not recognize it — a typo in
    #: the reviewer's URL, a withdrawn record, or (for OpenReview) no search hit carrying the
    #: exact forum id. Distinct from ``no_search_hit``, which means we never had an id to try.
    "id_not_found",
)

# ── the mining tool schema ────────────────────────────────────────────────────────

#: One call per paper. Notice what the model is *not* asked for: no ids, no roles, no
#: "is this a retrieval target", no stratum, no decisiveness. Those are all derived, so none of
#: them can be flattered by the prompt.
MINE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_novelty_arguments",
        "description": (
            "Record every place the reviewers of this paper argued about its novelty, "
            "originality, or the significance of its ideas relative to prior work — in either "
            "direction. Quote verbatim. Do not infer arguments the reviewers did not make."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "arguments": {
                    "type": "array",
                    "description": (
                        "One entry per distinct novelty argument. An empty list is a valid and "
                        "common answer: many papers are never faulted on novelty at all, and "
                        "inventing an argument to fill this list corrupts the control group."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "review_id": {
                                "type": "string",
                                "description": (
                                    "The review_id of the reviewer who wrote this. Must be one "
                                    "of the ids listed in the prompt."
                                ),
                            },
                            "polarity": {
                                "type": "string",
                                "enum": list(POLARITIES),
                                "description": (
                                    "objection = novelty is questioned; strength = novelty is "
                                    "praised; neutral_mention = novelty discussed without a verdict."
                                ),
                            },
                            "concern_type": {
                                "type": "string",
                                "enum": list(CONCERN_TYPES),
                            },
                            "quote": {
                                "type": "string",
                                "description": (
                                    "Verbatim span from THIS reviewer's own text, copied exactly. "
                                    "It is checked character-for-character against what that "
                                    "reviewer wrote; a paraphrase will be rejected."
                                ),
                            },
                            "explanation": {
                                "type": "string",
                                "description": "One sentence: what the reviewer is arguing.",
                            },
                            "referents": {
                                "type": "array",
                                "description": (
                                    "The specific things the reviewer named. Empty when the "
                                    "argument names nothing concrete — that is common and must "
                                    "not be padded."
                                ),
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "raw_name": {
                                            "type": "string",
                                            "description": (
                                                "Exactly as the reviewer wrote it, e.g. "
                                                "'FineFilter' or 'Zhu et al. (2025)'. Do not "
                                                "expand, correct or complete it."
                                            ),
                                        },
                                        "referent_type": {
                                            "type": "string",
                                            "enum": list(REFERENT_TYPES),
                                            "description": (
                                                "What kind of thing this is. 'BEIR' and 'MTEB' "
                                                "are dataset_or_benchmark, not prior_paper."
                                            ),
                                        },
                                        "arxiv_id_hint": {
                                            "type": "string",
                                            "description": (
                                                "The arXiv id ONLY if the reviewer wrote one. "
                                                "Leave empty otherwise — do not recall or guess "
                                                "an id from memory."
                                            ),
                                        },
                                        "composition_group": {
                                            "type": "integer",
                                            "description": (
                                                "For a 'this is just X plus Y' argument, give "
                                                "every component the same group number. Omit "
                                                "otherwise."
                                            ),
                                        },
                                    },
                                    "required": ["raw_name", "referent_type"],
                                },
                            },
                        },
                        "required": [
                            "review_id", "polarity", "concern_type", "quote", "explanation",
                            "referents",
                        ],
                    },
                },
                "summary": {
                    "type": "string",
                    "description": (
                        "Two sentences on what the committee collectively said about this "
                        "paper's novelty, or that they said nothing about it."
                    ),
                },
            },
            "required": ["arguments", "summary"],
        },
    },
}


# ── record shapes ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Resolution:
    """A reviewer-written name mapped to a canonical paper, with its provenance.

    ``candidates_considered`` is kept so the audit file can show a human the top few hits and let
    them adjudicate. That audit is not decoration: every automated step has a false-positive rate
    only a human pass can bound, and recovering unresolved names buys more measurable signal than
    any retriever tweak.
    """

    status: str = "unresolved"
    method: str = "none"
    confidence: str = "none"
    canonical_key: str = ""
    arxiv_id: str = ""
    s2_paper_id: str = ""
    title: str = ""
    published: str = ""
    abstract_head: str = ""
    match_ratio: float | None = None
    candidates_considered: tuple[dict, ...] = ()
    reason: str = "not_attempted"
    resolver_version: str = ""
    human_verdict: str | None = None

    @property
    def is_resolved(self) -> bool:
        return self.status == "resolved" and bool(self.canonical_key)


@dataclass(frozen=True)
class GoldArgument:
    """One reviewer, one verbatim quote, one polarity.

    ``quote_verified`` gates whether this argument may act as an oracle at all. An unverifiable
    quote is the miner's paraphrase rather than something a reviewer wrote, and the oracle here is
    *what reviewers said*. It is kept and reported — the rate is a quality signal about the
    miner — but excluded from the label set.
    """

    argument_id: str
    review_id: str
    reviewer_label: str
    polarity: str
    concern_type: str
    quote: str
    quote_verified: bool
    quote_offsets: tuple[int, int] | None
    explanation: str
    target_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoldTarget:
    """One thing a reviewer named, typed, resolved, and placed relative to the paper."""

    target_id: str
    raw_name: str
    referent_type: str
    role: str
    composition_group: int | None = None
    arxiv_id_hint: str = ""
    resolution: Resolution = field(default_factory=Resolution)
    citation_status: str = "unknown"
    citation_evidence: dict = field(default_factory=dict)
    temporal: str = "unknown"
    source_arguments: tuple[str, ...] = ()

    @property
    def is_retrieval_target(self) -> bool:
        """Whether this target counts toward a recall denominator.

        All four conditions are required, and each one excluded silently would corrupt the
        metric in the flattering direction: it must be a paper, resolved to something checkable,
        publishable before the target existed, and not already discussed in the paper's own text.
        """
        return (
            self.role == "retrieval_target"
            and self.resolution.is_resolved
            and self.temporal == "eligible"
            and self.citation_status in ("cited_only", "absent")
        )

    @property
    def is_scoop_candidate(self) -> bool:
        """A retrieval target the paper never cites — the headline stratum."""
        return self.is_retrieval_target and self.citation_status == "absent"


@dataclass(frozen=True)
class GoldRecord:
    """Everything the benchmark knows about one paper."""

    stem: str
    paper_id: str
    title: str
    decision: str
    accepted: bool
    average_rating: float | None
    n_reviewers: int
    n_objecting: int
    n_praising: int
    stratum: str
    consensus_tier: str
    decisiveness: dict
    arguments: tuple[GoldArgument, ...] = ()
    targets: tuple[GoldTarget, ...] = ()
    reference_quality: str = "absent"
    revision_flags: tuple[str, ...] = ()
    matched_control: str | None = None
    split: str = "dev"
    slice: str = "corpus"
    mine_version: str = ""
    resolve_version: str = ""
    summary: str = ""

    def retrieval_targets(self) -> tuple[GoldTarget, ...]:
        return tuple(t for t in self.targets if t.is_retrieval_target)

    def scoop_targets(self) -> tuple[GoldTarget, ...]:
        return tuple(t for t in self.targets if t.is_scoop_candidate)

    def verified_arguments(self) -> tuple[GoldArgument, ...]:
        return tuple(a for a in self.arguments if a.quote_verified)

    @property
    def is_negative(self) -> bool:
        return self.stratum in NEGATIVE_STRATA

    @property
    def is_control(self) -> bool:
        return self.stratum in CONTROL_STRATA
