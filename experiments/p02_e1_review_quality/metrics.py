"""Review-quality metrics from the Co-Reviewer paper, plus similarity to human reviews.

Three of the paper's metrics are under-specified in the source, so this module fixes an
operationalization and records it in the results JSON under ``operationalization`` — the
deviation is on the record rather than buried:

- **Informativeness** ``R_info = R_sec / (e^H · e^(1-R_asp))``. The paper computes ``R_sec``
  against a fixed list of expected manuscript sections; we compute it against *this paper's
  own* major sections, which is better grounded and free (Module 2 already produced them).
  The paper gives no normalizer for the hedge term, so ``H = min(1, hedge_rate / 0.05)``.
- **Conviction** is named but never defined. We use ``1 - hedged_sentence_ratio``, which
  reproduces the reported magnitude (LLM reviews > 0.90, humans 0.62-0.86).
- **Score-critique consistency** is likewise undefined. We report a free proxy: the rank
  correlation between the rating and a strengths/weaknesses balance index.

The leniency metric carries a caveat the report must print: human ratings on this corpus
use ICLR's even 0-10 scale and span 1.5-6.0, while our rubric spans 1-10 uniformly, so the
*absolute* inflation is scale-confounded. The arm-to-arm *change* in inflation is not, and
that is the number the ablation is actually about.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

from experiments.common import stats as S
from experiments.common.corpus import PaperRecord
from experiments.common.review_md import ILCRReviewLike, review_full_text, review_text_for_judge

#: Hedge cues (Hyland's taxonomy, trimmed to unambiguous items). "may" and "can" are
#: excluded: in reviews they are usually deontic ("the authors may wish to"), not epistemic.
HEDGE_CUES = frozenset("""
    might could would possibly perhaps probably apparently seemingly arguably
    presumably conceivably somewhat rather fairly relatively slightly
    suggests suggest indicating appears seem seems unclear uncertain
    likely unlikely potentially roughly approximately generally typically
    tends tend assume assumed assuming speculate speculative
""".split())

#: Review aspects, following Ghosal et al. as cited by the Co-Reviewer paper.
ASPECT_CUES = {
    "originality": {"novel", "novelty", "original", "originality", "new", "prior work",
                    "existing", "incremental", "contribution"},
    "significance": {"significant", "significance", "important", "impact", "useful",
                     "practical", "relevant", "matters"},
    "soundness": {"sound", "soundness", "correct", "rigorous", "proof", "theoretical",
                  "assumption", "valid", "experiment", "baseline", "ablation", "evaluation"},
    "clarity": {"clear", "clarity", "unclear", "readable", "confusing", "notation",
                "presentation", "writing", "typo", "figure", "table"},
}

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")

#: Hedge rate at which the hedge penalty saturates. The paper specifies no normalizer;
#: 5% of tokens is far beyond anything observed in either human or model reviews.
HEDGE_CAP = 0.05

OPERATIONALIZATION = {
    "informativeness": (
        "R_sec over the paper's own major sections (Module 2 paper_structure) rather than a "
        "fixed list; R_asp over four aspect cue-sets (Ghosal et al.); H = min(1, hedge_rate/0.05) "
        "since the paper specifies no hedge normalizer."
    ),
    "conviction": "1 - (hedged sentences / sentences); the paper names but never defines it.",
    "score_critique_consistency": (
        "Spearman(rating, balance index) across papers, where balance = "
        "(|strengths| - |weaknesses|) / (|strengths| + |weaknesses|); the paper does not define it."
    ),
    "stage_progression": (
        "Reproduced as chain truncations (baseline / coreviewer2 / coreviewer4) rather than "
        "the paper's agent-1..agent-4 table: agents 2 and 3 emit critiques, not reviews, so a "
        "'review after agent 2' does not exist as an artifact."
    ),
    "leniency": (
        "Paired (ai_rating - human average_rating). Absolute values are scale-confounded "
        "(human ratings here use ICLR's even 0-10 scale, span 1.5-6.0; our rubric is a "
        "uniform 1-10), so the arm-to-arm change is the interpretable quantity."
    ),
}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text or "") if s.strip()]


def words(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def hedge_stats(text: str) -> dict:
    toks = words(text)
    sents = sentences(text)
    hedged = sum(1 for s in sents if HEDGE_CUES & set(words(s)))
    n_hedges = sum(1 for w in toks if w in HEDGE_CUES)
    return {
        "n_tokens": len(toks),
        "n_sentences": len(sents),
        "n_hedges": n_hedges,
        "hedge_rate": (n_hedges / len(toks)) if toks else 0.0,
        "hedged_sentence_ratio": (hedged / len(sents)) if sents else 0.0,
    }


def conviction_score(text: str) -> float:
    return 1.0 - hedge_stats(text)["hedged_sentence_ratio"]


def _section_titles(paper_structure: dict | None) -> list[str]:
    if not paper_structure:
        return []
    out = []
    for section in paper_structure.get("sections", []):
        title = (section.get("title") or "").strip()
        low = title.lower()
        if not title or any(k in low for k in ("reference", "bibliograph", "appendix",
                                               "acknowledg", "front matter")):
            continue
        out.append(title)
    return out


def section_coverage(text: str, titles: Sequence[str]) -> float:
    """Fraction of the paper's own major sections the review engages with."""
    if not titles:
        return 0.0
    body = set(words(text))
    stop = {"the", "of", "and", "a", "an", "for", "to", "in", "on", "with"}
    hit = 0
    for title in titles:
        terms = {w for w in words(title) if len(w) > 3 and w not in stop and not w.isdigit()}
        if terms and terms & body:
            hit += 1
    return hit / len(titles)


def aspect_coverage(text: str) -> float:
    body = (text or "").lower()
    hit = sum(1 for cues in ASPECT_CUES.values() if any(c in body for c in cues))
    return hit / len(ASPECT_CUES)


def informativeness(text: str, section_titles: Sequence[str]) -> dict:
    """``R_info = R_sec / (e^H * e^(1-R_asp))`` — Co-Reviewer eq. 1."""
    r_sec = section_coverage(text, section_titles)
    r_asp = aspect_coverage(text)
    h = min(1.0, hedge_stats(text)["hedge_rate"] / HEDGE_CAP)
    return {"value": r_sec / (math.exp(h) * math.exp(1 - r_asp)),
            "r_sec": r_sec, "r_asp": r_asp, "h": h}


def balance_index(review: ILCRReviewLike) -> float | None:
    n_s, n_w = len(review.get("strengths") or []), len(review.get("weaknesses") or [])
    return None if (n_s + n_w) == 0 else (n_s - n_w) / (n_s + n_w)


def sentiment_polarity(text: str) -> float | None:
    """VADER compound, or ``None`` when the dependency is absent (recorded in the envelope)."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except Exception:
        return None
    global _VADER
    try:
        analyzer = _VADER
    except NameError:
        analyzer = _VADER = SentimentIntensityAnalyzer()
    # VADER caps at ~its own window; scoring per sentence and averaging is more stable on
    # multi-paragraph text than one call on the whole blob.
    sents = sentences(text) or [text or ""]
    scores = [analyzer.polarity_scores(s)["compound"] for s in sents]
    return sum(scores) / len(scores) if scores else None


def rouge_vs_human(ai_text: str, human_texts: Sequence[str]) -> dict | None:
    try:
        from rouge_score import rouge_scorer
    except Exception:
        return None
    if not human_texts or not ai_text:
        return None
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    per_ref = [scorer.score(ref, ai_text) for ref in human_texts]
    out = {}
    for key in ("rouge1", "rouge2", "rougeL"):
        f1s = [s[key].fmeasure for s in per_ref]
        out[key] = {"max": max(f1s), "mean": sum(f1s) / len(f1s)}
    return out


def paper_metrics(paper: PaperRecord, review: ILCRReviewLike, *,
                  section_titles: Sequence[str],
                  exclude_reviewers: Sequence[str] = ()) -> dict:
    """Everything computable for one (paper, arm) with no LLM call.

    ``exclude_reviewers`` drops human reviews from the ROUGE reference set. The human-holdout
    arm *is* one of those reviews, and comparing it against a reference set containing itself
    scores ~0.99 — a number that says nothing except that the text matches the text. Every
    other arm passes nothing here.
    """
    judge_text = review_text_for_judge(review)
    full_text = review_full_text(review)
    hedges = hedge_stats(full_text)
    rating = review.get("rating")
    human_avg = paper.average_rating

    return {
        "rating": rating,
        "confidence": review.get("confidence"),
        "human_average_rating": human_avg,
        "leniency": (rating - human_avg) if (rating is not None and human_avg is not None) else None,
        "informativeness": informativeness(judge_text, section_titles),
        "conviction": conviction_score(full_text),
        "hedge": hedges,
        "balance_index": balance_index(review),
        "sentiment": sentiment_polarity(full_text),
        "n_strengths": len(review.get("strengths") or []),
        "n_weaknesses": len(review.get("weaknesses") or []),
        "n_questions": len(review.get("questions") or []),
        "review_chars": len(full_text),
        "rouge": rouge_vs_human(full_text, [r.text() for r in paper.human_reviews
                                            if r.label not in set(exclude_reviewers)]),
        "rouge_excluded_reviewers": list(exclude_reviewers),
    }


def _values(per_paper: dict[str, dict], *path: str) -> list[float]:
    out = []
    for entry in per_paper.values():
        node = entry
        for key in path:
            node = (node or {}).get(key) if isinstance(node, dict) else None
        if isinstance(node, (int, float)):
            out.append(float(node))
    return out


def summarize_arm(per_paper: dict[str, dict], *, n_boot: int = 1000, seed: int = 42) -> dict:
    ratings = _values(per_paper, "rating")
    humans = _values(per_paper, "human_average_rating")
    summary = {
        "n_papers": len(per_paper),
        "informativeness": S.bootstrap_mean(_values(per_paper, "informativeness", "value"),
                                            n_boot=n_boot, seed=seed),
        "conviction": S.bootstrap_mean(_values(per_paper, "conviction"), n_boot=n_boot, seed=seed),
        "hedge_rate": S.bootstrap_mean(_values(per_paper, "hedge", "hedge_rate"),
                                       n_boot=n_boot, seed=seed),
        "rating_mean": S.bootstrap_mean(ratings, n_boot=n_boot, seed=seed),
        "leniency": S.bootstrap_mean(_values(per_paper, "leniency"), n_boot=n_boot, seed=seed),
        "n_weaknesses": S.bootstrap_mean(_values(per_paper, "n_weaknesses"),
                                         n_boot=n_boot, seed=seed),
        "sentiment": S.bootstrap_mean(_values(per_paper, "sentiment"), n_boot=n_boot, seed=seed),
        "rating_agreement": S.rating_agreement(ratings, humans),
        "sentiment_rating_corr": S.pearson(_values(per_paper, "sentiment"), ratings),
        "score_critique_consistency": S.spearman(_values(per_paper, "balance_index"), ratings),
        "operationalization": OPERATIONALIZATION,
    }
    rouge = _values(per_paper, "rouge", "rouge1", "max")
    if rouge:
        summary["rouge1_max"] = S.bootstrap_mean(rouge, n_boot=n_boot, seed=seed)
        summary["rouge2_max"] = S.bootstrap_mean(_values(per_paper, "rouge", "rouge2", "max"),
                                                 n_boot=n_boot, seed=seed)
        summary["rougeL_max"] = S.bootstrap_mean(_values(per_paper, "rouge", "rougeL", "max"),
                                                 n_boot=n_boot, seed=seed)
    return summary


#: Metrics compared arm-to-arm. Paired over the same papers — the only valid comparison at
#: this sample size.
PAIRED_METRICS = (
    ("informativeness", ("informativeness", "value")),
    ("conviction", ("conviction",)),
    ("hedge_rate", ("hedge", "hedge_rate")),
    ("rating", ("rating",)),
    ("leniency", ("leniency",)),
    ("n_weaknesses", ("n_weaknesses",)),
    ("sentiment", ("sentiment",)),
    ("rouge1_max", ("rouge", "rouge1", "max")),
)


def compare_arms(by_arm: dict[str, dict[str, dict]], base: str,
                 *, n_boot: int = 1000, seed: int = 42) -> dict:
    out: dict[str, dict] = {}
    base_papers = by_arm.get(base, {})
    for arm, per_paper in by_arm.items():
        if arm == base:
            continue
        shared = sorted(set(per_paper) & set(base_papers))
        deltas = {"n_papers": len(shared)}
        for label, path in PAIRED_METRICS:
            a = [_dig(per_paper[s], path) for s in shared]
            b = [_dig(base_papers[s], path) for s in shared]
            deltas[f"delta_{label}"] = S.bootstrap_paired_delta(a, b, n_boot=n_boot, seed=seed)
        out[f"{arm}_vs_{base}"] = deltas
    return out


def _dig(entry: dict, path: Sequence[str]):
    node = entry
    for key in path:
        node = (node or {}).get(key) if isinstance(node, dict) else None
    return node if isinstance(node, (int, float)) else None
