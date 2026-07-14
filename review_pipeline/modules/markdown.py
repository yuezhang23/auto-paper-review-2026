"""
Module 1 — Paper to Markdown.

Turns the paper source into markdown: either accepts a provided markdown file,
or runs DeepSeek-OCR on a PDF (GPU). The result is cached under the ``ocr``
stage and written to ``ctx.data["paper_md"]``.

This module keeps the OCR-vs-markdown branching that ``run_pipeline`` used to do
inline; the special case (a provided ``markdown_path`` always overwrites the
cache) is why it doesn't use the generic :meth:`PipelineModule.stage` envelope.
"""
from __future__ import annotations

from pathlib import Path

from review_pipeline.modules.base import PipelineContext, PipelineModule


class MarkdownModule(PipelineModule):
    name = "Module 1 · Paper to Markdown"

    def run(self, ctx: PipelineContext) -> None:
        cache = ctx.cache

        if ctx.markdown_path is not None:
            self._banner(f"using provided markdown file: {ctx.markdown_path}")
            paper_md = Path(ctx.markdown_path).read_text(encoding="utf-8")
            cache.save("ocr", paper_md)
        elif ctx.force_rerun or not cache.exists("ocr"):
            self._banner("converting PDF to Markdown (DeepSeek-OCR)")
            from review_pipeline.stages import ocr

            ocr_output_path = ctx.pdf_path.parent / f"{ctx.cache_key}_ocr_output"
            paper_md, _ = ocr.convert_pdf_to_markdown(
                ctx.paper_id, ctx.pdf_path, ocr_output_path, ocr_engine=ctx.ocr_engine
            )
            cache.save("ocr", paper_md)
            print(f"  Saved markdown ({len(paper_md):,} chars)")
        else:
            self._banner("OCR cache hit — loading existing markdown")
            paper_md = cache.load("ocr")

        ctx.data["paper_md"] = paper_md
