"""
Module 1 — Paper to Markdown.

Turns the paper source into markdown, from one of three inputs: a provided
markdown file, an arXiv ID, or a PDF to convert. It also (optionally) fetches the
target paper's real metadata.

Markdown acquisition precedence:
  1. a provided ``markdown_path`` is read directly (and overwrites the ``paper_md`` cache);
  2. otherwise a cached ``paper_md`` result is reused (unless ``--force-rerun``);
  3. otherwise, when an ``arxiv_id`` is given, the PDF is downloaded from arXiv and converted;
  4. otherwise the provided ``pdf_path`` is converted.

Supplying markdown directly is the common path, and the only one that costs nothing:
conversion goes through :mod:`review_pipeline.modules.shared.pdf2md` (MinerU's API, or the
local text layer when it is unavailable).

When ``arxiv_id`` is set, the paper's metadata (title/abstract/authors/categories)
is fetched via the ``paper_metadata`` stage and written to
``ctx.data["paper_metadata"]`` so downstream modules (e.g. Literature Search) can
ground on it. ``ctx.data["paper_metadata"]`` is always set (``None`` when no
arXiv ID), so downstream reads are uniform.

This module keeps the convert-vs-markdown branching that ``run_pipeline`` used to do
inline; the special case (a provided ``markdown_path`` always overwrites the
cache) is why the markdown step doesn't use the generic :meth:`PipelineModule.stage`
envelope.
"""
from __future__ import annotations
from pathlib import Path
from review_pipeline.modules.base import PipelineContext, PipelineModule


class MarkdownModule(PipelineModule):
    name = "Module 1 · Paper to Markdown"

    def run(self, ctx: PipelineContext) -> None:
        cache = ctx.cache

        # ── Target metadata (arXiv ID only) ───────────────────────────────────
        # Fetched independently of the markdown branch, so an arXiv ID combined
        # with a provided --markdown still attaches metadata without a download.
        meta = None
        if ctx.arxiv_id:
            from review_pipeline.modules.shared import arxiv_client

            self._banner(f"fetching arXiv metadata: {ctx.arxiv_id}")
            meta_map = self.stage(
                ctx, "paper_metadata",
                lambda: arxiv_client.fetch_metadata([ctx.arxiv_id]),
                label="Stage 5t · target metadata",
            )
            canonical = ctx.arxiv_id.split("v")[0]  # match fetch_metadata's keying
            meta = (meta_map or {}).get(canonical) or (meta_map or {}).get(ctx.arxiv_id)
            if meta:
                print(f"  metadata: {meta.get('title', '')!r}")
            else:
                print(f"  WARNING: no metadata found for arXiv:{ctx.arxiv_id}")
        ctx.data["paper_metadata"] = meta

        # ── Markdown acquisition ──────────────────────────────────────────────
        if ctx.markdown_path is not None:
            self._banner(f"using provided markdown file: {ctx.markdown_path}")
            paper_md = Path(ctx.markdown_path).read_text(encoding="utf-8")
            cache.save("paper_md", paper_md)
        elif not ctx.force_rerun and cache.exists("paper_md") and cache.load("paper_md"):
            self._banner("markdown cache hit — loading existing markdown")
            paper_md = cache.load("paper_md")
        else:
            if ctx.arxiv_id and (ctx.pdf_path is None or not Path(ctx.pdf_path).exists()):
                from review_pipeline.modules.shared import arxiv_client

                self._banner(f"downloading PDF from arXiv: {ctx.arxiv_id}")
                pdf_url = meta.get("pdf_url") if meta else None
                ctx.pdf_path = arxiv_client.download(
                    ctx.arxiv_id, cache.dir, pdf_url=pdf_url,
                )
                print(f"  Saved PDF: {ctx.pdf_path}")

            if ctx.pdf_path is None or not Path(ctx.pdf_path).exists():
                raise FileNotFoundError(
                    "Module 1 has nothing to read: no --markdown file, no cached markdown, "
                    f"and no readable PDF at {ctx.pdf_path!r}."
                )

            self._banner("converting PDF to Markdown")
            from review_pipeline.modules.shared import pdf2md

            paper_md, parsed = pdf2md.convert_pdf_to_markdown(
                ctx.cache_key, ctx.pdf_path, output_dir=cache.dir,
            )
            if parsed.warning:
                print(f"  WARNING: {parsed.warning}")
            cache.save("paper_md", paper_md)
            print(f"  Saved markdown via {parsed.provider} ({len(paper_md):,} chars)")

        ctx.data["paper_md"] = paper_md
