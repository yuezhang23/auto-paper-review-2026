"""What a section *is*, decided without an LLM.

The scorer used to ask a model, once per paper, how each section should be presented to each
of the 7 dimensions, and cached the answer into a git-tracked markdown table keyed by the
section's literal heading. That had three problems: it cost a call, the table filled with
paper-specific headings (``H LICENSE``, ``2 FOUNDATIONS: HOW NOISE …``) that cannot
generalize, and because the table was mutated at runtime the reading plan — and therefore the
score — became a function of the order papers happened to be processed in.

A section's *role* is recoverable from its title by rule. That is all the downstream code
needs: which shard extracts evidence from it, and whether its full text is worth sending.
Anything unrecognized is ``unknown`` and is treated as body text, so the failure mode is
"we sent it anyway", never "we silently dropped it".
"""
from __future__ import annotations

import re
from typing import Literal

SectionRole = Literal[
    "front", "abstract", "intro", "related", "background", "method",
    "experiments", "results", "ablation", "discussion", "limitations",
    "conclusion", "references", "appendix", "admin", "unknown",
]

#: Leading enumerators to strip: "3", "3.2", "A.", "IV.".
_LEADING_LABEL = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*|[A-H]|[ivxlIVXL]+)[.):]?\s+"
)
_DROP = re.compile(r"[*`_#]")


def normalize_title(title: str) -> str:
    """``"4  EXPERIMENTS *"`` → ``"experiments"``."""
    text = _DROP.sub("", title or "").strip()
    text = _LEADING_LABEL.sub("", text)
    return re.sub(r"\s+", " ", text).strip(" .:-").lower()


#: Ordered longest-first within each role so "related work" wins over "work".
_ROLE_PATTERNS: tuple[tuple[SectionRole, tuple[str, ...]], ...] = (
    ("admin", ("license", "declaration of llm usage", "llm usage", "reproducibility statement",
               "reproducibility checklist", "ethics statement", "acknowledgment",
               "acknowledgement", "acknowledgments", "acknowledgements",
               "author contributions", "funding", "disclosure", "checklist")),
    ("references", ("references", "bibliography", "works cited")),
    ("abstract", ("abstract",)),
    ("front", ("front matter", "title page")),
    ("related", ("related work", "related works", "prior work", "literature review")),
    ("intro", ("introduction", "intro", "motivation")),
    ("background", ("background", "preliminaries", "preliminary", "notation",
                    "problem statement", "problem formulation", "problem setting")),
    ("ablation", ("ablation", "ablations", "ablation study", "ablation studies",
                  "sensitivity analysis")),
    ("experiments", ("experimental setup", "experiment setup", "experiments", "experiment",
                     "setup", "implementation details", "evaluation setup", "datasets",
                     "benchmark", "benchmarks", "evaluation protocol")),
    # "analysis" is deliberately absent: it is a substring of method titles like "PEARL:
    # Perturbation Analysis for …", and the substring fallback below would file those as
    # results. A section that is really an analysis of results says so more specifically.
    ("results", ("results", "experimental results", "main results", "evaluation",
                 "empirical results", "findings")),
    ("method", ("method", "methods", "methodology", "approach", "our approach", "model",
                "architecture", "framework", "algorithm", "proposed method", "design")),
    ("limitations", ("limitations", "limitation", "threats to validity", "failure cases",
                     "broader impact", "broader impacts", "societal impact")),
    ("discussion", ("discussion", "discussions")),
    ("conclusion", ("conclusion", "conclusions", "concluding remarks", "summary",
                    "future work")),
    ("appendix", ("appendix", "appendices", "supplementary", "supplementary material",
                  "additional results", "additional experiments", "proofs", "proof")),
)


def section_role(title: str) -> SectionRole:
    """The role of a section, from its title alone. Never calls a model."""
    name = normalize_title(title)
    if not name:
        return "unknown"
    for role, keys in _ROLE_PATTERNS:
        for key in keys:
            if name == key or name.startswith(key + " ") or name.startswith(key + ":"):
                return role
    # An appendix is often only identifiable by its letter enumerator ("B FRAG DETAILS").
    if re.match(r"^\s*[A-H][.) ]", (title or "").strip()) and not name.startswith(("abstract",)):
        return "appendix"
    for role, keys in _ROLE_PATTERNS:
        for key in keys:
            if key in name:
                return role
    return "unknown"


#: Roles whose full text is replaced by a visible stub. References become derived facts
#: (count, year span) — 10k characters of citation strings is the worst signal-per-token in
#: the paper. Admin sections say nothing about quality.
STUB_ROLES: frozenset[str] = frozenset({"references", "admin"})

#: Pass A shards: (name, roles, record budget). Sharding is deterministic and by role, so no
#: section is sent twice and total Pass A input stays at roughly one copy of the paper. The
#: experiments/results shard gets the largest budget because it is numeric-dense and a single
#: call over a whole paper reliably under-extracts its tail.
SHARDS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("framing",   ("front", "abstract", "intro", "related"), 12),
    ("method",    ("background", "method"), 10),
    ("evidence",  ("experiments", "results", "ablation", "unknown"), 18),
    ("closing",   ("discussion", "limitations", "conclusion", "appendix"), 8),
)

#: Per-dimension band descriptions. The generic 1-10 scale in ``tools.SCORE_SCALE_GUIDE``
#: says what a band means in general; these say what it means *for this dimension*, which is
#: the standard fix for LLM judges collapsing every paper into 5-7.
DIMENSION_ANCHORS: dict[str, str] = {
    "originality": (
        "8-10: introduces a mechanism the field did not have (new objective, architecture, or "
        "formulation), or bridges fields in a non-obvious way.\n"
        "5-7: a real but incremental step — a sensible combination or extension of known parts.\n"
        "1-4: a delta on an existing method, or a known idea applied to a new dataset."
    ),
    "importance_of_research_question": (
        "8-10: answering it changes what others work on.\n"
        "5-7: a real question within an active subfield.\n"
        "1-4: narrow, or motivated mainly by the availability of a method."
    ),
    "claims_well_supported": (
        "8-10: every headline claim has evidence of the right kind and scope, and the paper "
        "states where it does not hold.\n"
        "5-7: main claims supported, some reach beyond the evidence.\n"
        "1-4: central claims rest on evidence that cannot carry them (single seed, one "
        "dataset, no variance, or a metric that does not measure the claim)."
    ),
    "soundness_of_experiments": (
        "8-10: baselines are the right ones and fairly tuned, variance is reported, ablations "
        "isolate the contribution.\n"
        "5-7: reasonable design with identifiable gaps.\n"
        "1-4: missing or weak baselines, no variance, or comparisons that are not like-for-like."
    ),
    "clarity_of_writing": (
        "8-10: a competent reader could reimplement it from the paper.\n"
        "5-7: readable, with sections that need re-reading.\n"
        "1-4: key definitions or method steps cannot be recovered from the text."
    ),
    "value_to_research_community": (
        "8-10: others can build on it directly — released code, data, or a benchmark that "
        "fills a real gap.\n"
        "5-7: useful findings, limited reusable artifact.\n"
        "1-4: little that transfers beyond this paper."
    ),
    "contextualization_relative_to_prior_work": (
        "8-10: positions itself precisely against the closest work and compares against it.\n"
        "5-7: cites the area but leaves the nearest work uncompared.\n"
        "1-4: misses or misrepresents work a reviewer would consider essential."
    ),
}
