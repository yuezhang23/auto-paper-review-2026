"""The artifact contract between the Colab notebook and this repo.

``validate`` is vendored verbatim into the notebook runner, so a malformed run fails **on
Colab, before the download**, rather than after the GPU session has ended and the machine
is gone.

The per-paper ``markdown_sha256`` in the config is the part that earns its keep: it catches
"you ran a slightly different corpus" at ingest time, which would otherwise silently
corrupt every comparison downstream and be nearly impossible to notice later.
"""
from __future__ import annotations

from typing import Any

SCHEMA_VERSION = "deepreviewer-run/1"

REQUIRED_CONFIG_FIELDS = (
    "arm", "model_id", "mode", "dtype", "max_model_len", "max_input_tokens",
    "max_output_tokens", "corpus",
)
REQUIRED_CORPUS_FIELDS = ("n", "stems", "markdown_sha256")
REQUIRED_PAPER_FIELDS = ("stem", "status")
VALID_STATUSES = ("ok", "error", "empty_output", "oom", "skipped")


def validate(envelope: Any) -> list[str]:
    """Return a list of human-readable problems. Empty list means valid."""
    problems: list[str] = []

    if not isinstance(envelope, dict):
        return ["envelope is not a JSON object"]
    if envelope.get("schema") != SCHEMA_VERSION:
        problems.append(f"schema must be {SCHEMA_VERSION!r}, got {envelope.get('schema')!r}")

    config = envelope.get("config")
    if not isinstance(config, dict):
        problems.append("config missing or not an object")
        config = {}
    for field in REQUIRED_CONFIG_FIELDS:
        if field not in config:
            problems.append(f"config.{field} missing")

    corpus = config.get("corpus") or {}
    for field in REQUIRED_CORPUS_FIELDS:
        if field not in corpus:
            problems.append(f"config.corpus.{field} missing")
    stems = corpus.get("stems") or []
    shas = corpus.get("markdown_sha256") or {}
    if stems and shas and set(stems) - set(shas):
        problems.append(f"markdown_sha256 missing entries for {sorted(set(stems) - set(shas))[:5]}")

    papers = envelope.get("papers")
    if not isinstance(papers, dict):
        problems.append("papers missing or not an object")
        papers = {}
    for stem, paper in papers.items():
        if not isinstance(paper, dict):
            problems.append(f"papers[{stem}] is not an object")
            continue
        for field in REQUIRED_PAPER_FIELDS:
            if field not in paper:
                problems.append(f"papers[{stem}].{field} missing")
        status = paper.get("status")
        if status not in VALID_STATUSES:
            problems.append(f"papers[{stem}].status {status!r} not in {VALID_STATUSES}")
        if status == "ok":
            if not (paper.get("raw_text") or "").strip():
                problems.append(f"papers[{stem}] status=ok but raw_text is empty")
            if not isinstance(paper.get("parsed"), dict):
                problems.append(f"papers[{stem}] status=ok but parsed is not an object")

    if stems:
        missing = set(stems) - set(papers)
        if missing:
            problems.append(f"papers missing entries for {sorted(missing)[:5]} "
                            f"({len(missing)} total)")
    return problems


def corpus_descriptor(corpus) -> dict:
    """The ``config.corpus`` block, computed locally so ingest can compare against it."""
    import hashlib

    stems, shas = [], {}
    for paper in corpus:
        if paper.markdown_path is None:
            continue
        stems.append(paper.stem)
        shas[paper.stem] = hashlib.sha256(
            paper.markdown().encode("utf-8")).hexdigest()
    return {"n": len(stems), "stems": stems, "markdown_sha256": shas}


def compare_corpus(local: dict, remote: dict) -> list[str]:
    """Differences between the corpus the notebook ran and the one we have locally."""
    problems = []
    local_shas, remote_shas = local.get("markdown_sha256", {}), remote.get("markdown_sha256", {})
    only_remote = set(remote_shas) - set(local_shas)
    if only_remote:
        problems.append(f"run contains papers not in the local corpus: {sorted(only_remote)[:5]}")
    mismatched = [s for s in set(local_shas) & set(remote_shas)
                  if local_shas[s] != remote_shas[s]]
    if mismatched:
        problems.append(
            f"markdown content differs for {sorted(mismatched)[:5]} "
            f"({len(mismatched)} papers) — the notebook ran a different version of the corpus")
    return problems
