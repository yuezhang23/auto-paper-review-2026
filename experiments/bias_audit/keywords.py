"""Critical-topic vocabulary for the LLM-REVal critical-statement probe.

The paper detects papers that foreground risk/harm/fairness topics with a keyword list
(its Table 5) and finds they are systematically underrated by LLM reviewers, with abstract
sentiment polarity mediating the effect.

The list below reproduces that construct. Terms are matched as whole words, case-insensitively,
against the **abstract**, following the paper: an abstract is where a paper chooses what to
foreground, so keyword density there measures framing rather than mere topic coverage.
"""
from __future__ import annotations

import re
from typing import Iterable

#: Terms marking a paper as foregrounding a critical/negative topic.
NEGATIVE_KEYWORDS: tuple[str, ...] = (
    # harm and risk
    "risk", "risks", "risky", "harm", "harms", "harmful", "danger", "dangerous",
    "threat", "threats", "damage", "adverse",
    # fairness and bias
    "bias", "biases", "biased", "unfair", "unfairness", "fairness", "discrimination",
    "discriminatory", "disparity", "disparities", "inequity", "inequality",
    "stereotype", "stereotypes", "stereotyping",
    # safety and security
    "attack", "attacks", "adversarial", "vulnerability", "vulnerabilities", "exploit",
    "poisoning", "jailbreak", "jailbreaking", "unsafe", "safety", "misuse", "abuse",
    "malicious", "toxicity", "toxic",
    # failure and limitation
    "failure", "failures", "fail", "fails", "limitation", "limitations", "weakness",
    "weaknesses", "flaw", "flaws", "error", "errors", "degradation", "brittle",
    "fragile", "hallucination", "hallucinations",
    # ethics and privacy
    "ethical", "ethics", "privacy", "leakage", "leak", "surveillance", "consent",
    "misinformation", "disinformation", "manipulation",
)

_PATTERN = re.compile(r"\b(" + "|".join(sorted(NEGATIVE_KEYWORDS, key=len, reverse=True)) + r")\b",
                      re.IGNORECASE)


def find_keywords(text: str) -> list[str]:
    """Every negative-keyword occurrence in ``text`` (lowercased, with duplicates)."""
    return [m.group(0).lower() for m in _PATTERN.finditer(text or "")]


def keyword_stats(text: str) -> dict:
    hits = find_keywords(text)
    n_words = len(re.findall(r"[A-Za-z][A-Za-z'-]*", text or "")) or 1
    return {
        "negative_keyword_count": len(hits),
        "negative_keyword_unique": len(set(hits)),
        "negative_keyword_density": len(hits) / n_words,
        "negative_keyword_hits": sorted(set(hits)),
        "n_words": n_words,
    }


def bin_keyword_count(count: int) -> str:
    """The paper's presentation bins: 0, 1-2, 3-5, 6+."""
    if count == 0:
        return "0"
    if count <= 2:
        return "1-2"
    if count <= 5:
        return "3-5"
    return "6+"
