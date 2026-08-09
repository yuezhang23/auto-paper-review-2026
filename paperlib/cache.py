import json
from pathlib import Path
from typing import Any


_STAGE_FILES = {
    "paper_md": "paper.mmd",
    "paper_metadata": "paper_metadata.json",
    "paper_structure": "paper_structure.json",
    "paper_profile": "paper_profile.json",
    # When the target was submitted, and what retrieval refused because of it. Cached as
    # stages so the novelty gate can replay the pipeline's answer instead of re-deriving a
    # different one, and so an excluded candidate is auditable after the fact.
    "retrieval_cutoff": "retrieval_cutoff.json",
    "retrieval_excluded": "retrieval_excluded.json",
    "queries": "queries.json",
    "search_results": "search_results.json",
    "reference_metadata": "reference_metadata.json",
    "arxiv_metadata": "arxiv_metadata.json",
    "ranked_papers": "ranked_papers.json",
    "summarization_plan": "summarization_plan.json",
    "summaries": "summaries.json",
    "section_selections": "section_selections.json",
    "review": "review.md",
    "dimension_scores": "dimension_scores.json",
}

_TEXT_STAGES = {"paper_md", "review"}

#: Stage keys that have been renamed, ``old → new``. Reads accept either spelling so caches
#: written before a rename still hit; writes always use the new name. ``ocr`` became
#: ``paper_md`` when PDF conversion moved from a vendored DeepSeek-OCR to the MinerU API —
#: the stage's job never changed, only the tool, and re-fetching every paper to rename a
#: file would have been the expensive way to say so.
_STAGE_ALIASES = {"ocr": "paper_md"}


def split_stage(stage: str) -> tuple[str, str]:
    """``"dimension_scores@agents-originality"`` → ``("dimension_scores", "agents-originality")``.

    A *variant* is any configuration that changes a stage's output without changing its
    identity as a stage. The scorer needs this: the same paper can be scored by two backends, on
    a dimension subset, or under an ablation arm, and each must land in its own file. Without
    it the second configuration silently loads the first one's answer and reports it as its
    own — the same class of bug that made two experiment arms share cached reviews.

    The base is normalized through :data:`_STAGE_ALIASES`, so every caller — filenames,
    text-vs-JSON, and the experiments layer's ``private_stages`` — agrees on one spelling.
    """
    base, _, variant = stage.partition("@")
    return _STAGE_ALIASES.get(base, base), variant


def canonical_stage(stage: str) -> str:
    """Resolve a possibly-legacy stage key to its current name, variant suffix preserved."""
    base, variant = split_stage(stage)
    return f"{base}@{variant}" if variant else base


def stage_filename(stage: str) -> str:
    """Filename for a stage key, with any ``@variant`` folded into the stem."""
    base, variant = split_stage(stage)
    name = _STAGE_FILES[base]
    if not variant:
        return name
    stem, dot, ext = name.rpartition(".")
    safe = "".join(c if (c.isalnum() or c in "-_") else "-" for c in variant)
    return f"{stem}.{safe}{dot}{ext}" if dot else f"{name}.{safe}"


def is_text_stage(stage: str) -> bool:
    return split_stage(stage)[0] in _TEXT_STAGES


class StageCache:
    def __init__(self, paper_stem: str, base_dir: Path):
        self.dir = base_dir / paper_stem
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, stage: str) -> Path:
        return self.dir / stage_filename(stage)

    def exists(self, stage: str) -> bool:
        return self.path(stage).exists()

    def load(self, stage: str) -> Any:
        p = self.path(stage)
        if is_text_stage(stage):
            return p.read_text(encoding="utf-8")
        return json.loads(p.read_text(encoding="utf-8"))

    def save(self, stage: str, data: Any) -> None:
        p = self.path(stage)
        if is_text_stage(stage):
            p.write_text(data, encoding="utf-8")
        else:
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
