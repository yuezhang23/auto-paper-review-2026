"""Recognizing a paper by the name other papers cite it under.

The baselines a paper runs against are the strongest novelty evidence available: the authors
themselves picked them as the closest comparable work, and their numbers sit in the same table,
so the setting is matched *by construction* — the one thing a comparability gate is hardest to
establish otherwise. Finding them means matching a name written in a results table against a
title written in a bibliography, and those are frequently not the same string.

Papers are routinely cited by an acronym their own title merely **spells out**. This corpus
cites ``LCT`` for *Long Context Tuning for Video Generation*, ``IC-LoRA`` for *In-Context LoRA
for Diffusion Transformers*, ``LoZO`` for *Low-rank Zeroth-Order*, ``SubZero`` for *Subspace
Zeroth-order*. None of those strings occurs in the title it refers to, so literal matching found
0 of 4 baselines on the first papers this was tried on.

Lives in ``modules/shared`` because three callers need the same answer: the retired pipeline ordered its
candidate pool with it, the novelty pool promotes baselines with it, and the recall harness
measures against human-named works with it. A second implementation would silently disagree.
"""
from __future__ import annotations

import re
from typing import Sequence

_NON_WORD = re.compile(r"[^a-z0-9]+")

#: Words that carry no initial in an acronym.
_STOP = frozenset("for of the a an with and in to on via using from at by as is are".split())

#: Below this many characters a name is too short to match on: the false-positive rate swamps
#: any recall (two- and three-letter runs occur inside ordinary words).
MIN_NAME_CHARS = 3


def norm(text: str) -> str:
    return _NON_WORD.sub(" ", (text or "").lower()).strip()


def title_acronyms(title: str) -> set[str]:
    """Acronyms a title could plausibly be cited by.

    Two shapes cover almost all of it — pure initials (**L**ong **C**ontext **T**uning) and
    initials followed by one whole word (**I**n-**C**ontext **LoRA**) — so both are generated
    over every prefix of the title's content words and the caller tests membership.
    """
    # The leading word always counts even when it is a stopword: "In-Context LoRA" is cited as
    # IC-LoRA, and dropping the "In" turns that into CLoRA and loses the match.
    raw = [w for w in norm(title).split() if w]
    words = raw[:1] + [w for w in raw[1:] if w not in _STOP]
    out: set[str] = set()
    for k in range(2, min(len(words), 6) + 1):
        out.add("".join(w[0] for w in words[:k]))
        out.add("".join(w[0] for w in words[:k - 1]) + words[k - 1])
    return out


#: Bounds on a prefix blend, all present to hold the false-positive rate down. Measured over
#: 19,270 cross-paper (name, title) pairs built from this corpus's own ground truth, these
#: settings cost **0.40%** false positives (78 pairs) while taking the known true cases from
#: 4/8 to 8/8. The false matches are things like "LoRA" landing on a title containing *Lo*cal
#: and *Ra*g — a tolerable price, and one that only ever adds a candidate to a pool the
#: adjudicator then examines on content.
MIN_BLEND_CHARS = 4
MAX_BLEND_CHUNKS = 4
#: At least one chunk must be a real prefix rather than a bare initial; an all-initials reading
#: is :func:`title_acronyms`'s job and allowing it here would just duplicate that with worse
#: bounds.
MIN_LONG_CHUNKS = 1


def prefix_blend(name: str, title: str) -> bool:
    """Is ``name`` built from the leading letters of words in ``title``?

    The third naming shape, and the one :func:`title_acronyms` cannot reach, because real
    acronyms mix prefixes and initials freely:

    * ``SubZero`` = **Sub**space **Zero**th-order — two prefixes, and *in reverse title order*;
    * ``LoZO`` = **Lo**w-rank **Z**eroth-**O**rder — one prefix then two bare initials.

    Both are works a reviewer named when arguing a paper was not novel, and retrieval could not
    recognize either. Each title word may be consumed once, in any order, contributing one or
    more of its leading characters.
    """
    key = norm(name).replace(" ", "")
    if len(key) < MIN_BLEND_CHARS:
        return False
    words = [w for w in norm(title).split() if w not in _STOP]
    if not words:
        return False

    def cover(rest: str, available: tuple[str, ...], chunks: int, long_chunks: int) -> bool:
        if not rest:
            return long_chunks >= MIN_LONG_CHUNKS
        if chunks >= MAX_BLEND_CHUNKS:
            return False
        for i, word in enumerate(available):
            # Longest viable chunk first: a longer agreement is far less likely to be chance,
            # and finding it early prunes the search.
            for size in range(min(len(word), len(rest)), 0, -1):
                if rest[:size] == word[:size]:
                    remaining = available[:i] + available[i + 1:]
                    if cover(rest[size:], remaining, chunks + 1,
                             long_chunks + (size >= 2)):
                        return True
        return False

    return cover(key, tuple(words), 0, 0)


def matches_name(name: str, title: str, haystack: str = "") -> bool:
    """Does ``name`` refer to the work titled ``title``?

    Three shapes, cheapest first: a word-bounded literal mention in title or ``haystack`` (so
    ``LCT`` does not hit "collecting"), then the initials acronym, then the prefix blend.
    """
    key = norm(name)
    if len(key) < MIN_NAME_CHARS:
        return False
    text = norm(f"{title} {haystack}")
    if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", text):
        return True
    compact = key.replace(" ", "")
    return compact in title_acronyms(title) or prefix_blend(key, title)


def mark_baselines(candidates: Sequence[dict], keys: Sequence[str]) -> int:
    """Flag candidates matching a baseline the paper runs against; return how many matched.

    Sets ``is_baseline`` on every candidate and ``baseline_match`` on the ones that hit. Misses
    are safe — the work stays in the pool as an ordinary citation and only loses its priority
    slot — so this can afford to be conservative.
    """
    hits = 0
    for entry in candidates:
        title = entry.get("title", "")
        matched = [k for k in keys if matches_name(k, title, entry.get("abstract", ""))]
        entry["is_baseline"] = bool(matched)
        if matched:
            entry["baseline_match"] = matched[0]
            hits += 1
    return hits
