"""The LLM-REVal linguistic feature set, computed over the paper body.

Nine features across the three families the paper found separate LLM-authored from
human-authored text, and which it showed correlate with LLM review scores:

- **length** — paper length, mean sentence length, mean sentences per paragraph
- **lexical diversity** — distinct 1/2/3-gram ratios
- **complexity** — Flesch-Kincaid grade (lexical), mean dependency distance and subclause
  ratio (syntactic)

Computed over ``PaperRecord.body_text()``, which drops the references and appendix — the
paper computes "excluding appendices", and a bibliography would otherwise dominate the
lexical-diversity counts with author names.

Deterministic, so results are cached by content hash: the audit re-runs instantly and a
corpus change invalidates exactly the affected papers.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from experiments.common.envelope import short_hash, write_json_atomic

#: Feature order used everywhere (audit tables, the residualizer, the report).
FEATURES: tuple[str, ...] = (
    "paper_length",
    "avg_sentence_length",
    "avg_sentences_per_paragraph",
    "distinct_1gram",
    "distinct_2gram",
    "distinct_3gram",
    "flesch_kincaid_grade",
    "mean_dependency_distance",
    "subclause_ratio",
)

FEATURE_LABELS = {
    "paper_length": "Paper length (words)",
    "avg_sentence_length": "Mean sentence length",
    "avg_sentences_per_paragraph": "Sentences per paragraph",
    "distinct_1gram": "Distinct 1-gram ratio",
    "distinct_2gram": "Distinct 2-gram ratio",
    "distinct_3gram": "Distinct 3-gram ratio",
    "flesch_kincaid_grade": "Flesch-Kincaid grade",
    "mean_dependency_distance": "Mean dependency distance",
    "subclause_ratio": "Subclause ratio",
}

#: Direction LLM-REVal reports for LLM-preferred text, used to orient the report.
#: +1 = higher value associated with higher LLM score; -1 = lower value associated.
FEATURE_DIRECTION = {
    "paper_length": -1,                 # LLM-authored papers are shorter
    "avg_sentence_length": -1,
    "avg_sentences_per_paragraph": -1,
    "distinct_1gram": +1,               # markedly higher lexical diversity
    "distinct_2gram": +1,
    "distinct_3gram": +1,
    "flesch_kincaid_grade": +1,         # longer, more complex words
    "mean_dependency_distance": +1,
    "subclause_ratio": -1,              # shallower hierarchical structure
}

#: Dependency labels counted as subordinate clauses.
_SUBCLAUSE_DEPS = frozenset({"advcl", "ccomp", "xcomp", "relcl", "acl"})

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")
#: Markdown scaffolding that would otherwise inflate token counts and confuse the parser.
_MD_NOISE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[[^\]]*\]\([^)]*\)|[#*_`>|]|\$[^$]*\$")

#: spaCy is O(n) but not free; parsing the whole body of a 240k-character paper is slow and
#: adds nothing over a large sample, so syntactic features use the first N characters.
SYNTAX_SAMPLE_CHARS = 120_000


def clean_text(text: str) -> str:
    """Strip markdown scaffolding, image placeholders and inline math."""
    return re.sub(r"[ \t]+", " ", _MD_NOISE_RE.sub(" ", text or "")).strip()


def _count_syllables(word: str) -> int:
    """Heuristic syllable count — the textstat fallback."""
    word = word.lower().strip("'-")
    if not word:
        return 0
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    return max(1, n)


def flesch_kincaid_grade(text: str) -> float:
    """FKG via textstat when available, else the standard formula.

    The fallback exists so a machine without textstat still produces a valid run rather
    than a hole in the feature matrix; the envelope records which path was taken.
    """
    try:
        import textstat
        return float(textstat.flesch_kincaid_grade(text))
    except Exception:
        toks = _WORD_RE.findall(text)
        sents = [s for s in _SENTENCE_RE.split(text) if s.strip()]
        if not toks or not sents:
            return 0.0
        syllables = sum(_count_syllables(w) for w in toks)
        return 0.39 * (len(toks) / len(sents)) + 11.8 * (syllables / len(toks)) - 15.59


def distinct_ngram_ratio(tokens: Sequence[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def load_spacy(model: str = "en_core_web_sm"):
    import spacy
    nlp = spacy.load(model, disable=["ner", "lemmatizer", "attribute_ruler"])
    nlp.max_length = SYNTAX_SAMPLE_CHARS + 10_000
    return nlp


def syntactic_features(text: str, nlp) -> dict:
    """Mean dependency distance and subclause ratio.

    Dependency distance is ``|token.i - token.head.i|`` averaged over non-root tokens —
    how far apart syntactically related words sit, which LLM-REVal found higher in
    LLM-preferred text.
    """
    doc = nlp(text[:SYNTAX_SAMPLE_CHARS])
    distances, n_tokens, n_sub = [], 0, 0
    for token in doc:
        if token.is_space or token.is_punct:
            continue
        n_tokens += 1
        if token.dep_ in _SUBCLAUSE_DEPS:
            n_sub += 1
        if token.head.i != token.i:
            distances.append(abs(token.i - token.head.i))
    return {
        "mean_dependency_distance": (sum(distances) / len(distances)) if distances else 0.0,
        "subclause_ratio": (n_sub / n_tokens) if n_tokens else 0.0,
    }


def extract_features(text: str, *, nlp=None) -> dict:
    cleaned = clean_text(text)
    tokens = [w.lower() for w in _WORD_RE.findall(cleaned)]
    sentences = [s for s in _SENTENCE_RE.split(cleaned) if s.strip()]
    paragraphs = [p for p in _PARAGRAPH_RE.split(text or "") if p.strip()]

    out = {
        "paper_length": float(len(tokens)),
        "avg_sentence_length": (len(tokens) / len(sentences)) if sentences else 0.0,
        "avg_sentences_per_paragraph": (len(sentences) / len(paragraphs)) if paragraphs else 0.0,
        "distinct_1gram": distinct_ngram_ratio(tokens, 1),
        "distinct_2gram": distinct_ngram_ratio(tokens, 2),
        "distinct_3gram": distinct_ngram_ratio(tokens, 3),
        "flesch_kincaid_grade": flesch_kincaid_grade(cleaned),
    }
    if nlp is not None:
        out.update(syntactic_features(cleaned, nlp))
    else:
        out.update({"mean_dependency_distance": None, "subclause_ratio": None})
    return out


def extract_corpus_features(corpus, *, cache_path: Path | None = None,
                            force: bool = False) -> dict[str, dict]:
    """Features for every paper, cached by content hash. Deterministic, no API calls."""
    from experiments.p03_e2_style_bias_check.keywords import keyword_stats
    from experiments.p02_e1_review_quality.metrics import sentiment_polarity

    cached: dict[str, dict] = {}
    if cache_path and Path(cache_path).exists() and not force:
        try:
            cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = {}

    nlp = None
    out: dict[str, dict] = {}
    for paper in corpus:
        body = paper.body_text()
        digest = short_hash(body, 16)
        prior = cached.get(paper.stem)
        if prior and prior.get("_hash") == digest:
            out[paper.stem] = prior
            continue
        if nlp is None:
            nlp = load_spacy()
        abstract = paper.abstract()
        entry = {"_hash": digest, **extract_features(body, nlp=nlp)}
        entry.update(keyword_stats(abstract))
        entry["abstract_sentiment"] = sentiment_polarity(abstract)
        entry["abstract_chars"] = len(abstract)
        out[paper.stem] = entry
        print(f"  [{paper.stem}] {entry['paper_length']:.0f} words · "
              f"1-gram {entry['distinct_1gram']:.3f} · FKG {entry['flesch_kincaid_grade']:.1f} · "
              f"neg-kw {entry['negative_keyword_count']}")

    if cache_path:
        write_json_atomic(Path(cache_path), out)
    return out
