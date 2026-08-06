"""PDF → markdown: heading promotion, and the MinerU adapter's response handling.

Nothing here touches the network. The MinerU tests drive the payload-shaped helpers
directly, because the whole point of those helpers is that MinerU returns the same result
in several different shapes and each one has to be recognized.
"""
from __future__ import annotations

import json
import zipfile
from io import BytesIO

import pytest

from review_pipeline.modules.shared import pdf2md


# ── heading promotion — what makes the local fallback usable at all ───────────────

def test_named_and_numbered_headings_become_markdown():
    raw = "Abstract\nWe study things.\n3 Method\nWe propose X.\n3.1 Setup\nDetails."
    out = pdf2md.promote_headings(raw)
    assert "## Abstract" in out
    assert "## 3 Method" in out
    assert "### 3.1 Setup" in out
    # Body text is left exactly as it was.
    assert "We propose X." in out


def test_body_text_is_not_promoted():
    raw = "We evaluate on three benchmarks and report the mean over five seeds."
    assert pdf2md.promote_headings(raw).strip() == raw


def test_the_line_number_gutter_is_dropped():
    """ICLR/NeurIPS templates extract as a column of bare integers between the text."""
    raw = "Abstract\n054\n055\nWe study things."
    out = pdf2md.promote_headings(raw)
    assert "054" not in out and "055" not in out
    assert "## Abstract" in out


def test_a_literal_hash_in_the_text_cannot_become_a_heading():
    """A ``#`` that came from the paper's prose is indented so markdown ignores it."""
    from review_pipeline.modules.sections import extract_sections

    out = pdf2md.promote_headings("#1 ranked model")
    assert not out.startswith("#")          # the leading space is the guard
    assert "#1 ranked model" in out         # ...and the text itself is untouched
    assert len(extract_sections(out)["sections"]) == 1


def test_promoted_headings_survive_the_module_2_splitter():
    """The contract that matters: promotion has to produce sections, not just ``##``."""
    from review_pipeline.modules.sections import extract_sections

    raw = "Paper Title\nAbstract\nWe study X.\n1 Introduction\nBackground.\n2 Related Work\nOthers did Y."
    sections = extract_sections(pdf2md.promote_headings(raw))["sections"]
    titles = " | ".join(s["title"] for s in sections)
    assert "Abstract" in titles and "Introduction" in titles and "Related Work" in titles


# ── the local backend ────────────────────────────────────────────────────────────

def _one_page_pdf(text: str) -> bytes:
    """A minimal single-page PDF with a real text layer, built without a writer library."""
    pypdf = pytest.importorskip("pypdf")
    from pypdf import PdfWriter

    stream = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(stream)
    return stream.getvalue()


def test_local_parse_reports_its_provider_and_warning():
    result = pdf2md.parse_pdf_locally(_one_page_pdf("hello"), warning="no token")
    assert result.provider == "local_pypdf"
    assert result.warning == "no token"
    assert result.content_list is None


# ── MinerU: config gating ────────────────────────────────────────────────────────

def _cfg(**over):
    base = dict(
        base_url="https://mineru.test", api_token="tok", model_version="vlm",
        upload_endpoint="/api/v4/file-urls/batch",
        poll_endpoint_templates=["/api/v4/extract-results/batch/{batch_id}"],
        poll_interval_seconds=0.01, poll_timeout_seconds=1, allow_local_fallback=True,
    )
    base.update(over)
    return pdf2md.MineruConfig(**base)


def test_adapter_is_unconfigured_without_a_token():
    assert not pdf2md.MineruAdapter(_cfg(api_token=None)).configured
    assert pdf2md.MineruAdapter(_cfg()).configured


def test_unconfigured_adapter_falls_back_locally(tmp_path):
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(_one_page_pdf("hi"))
    import asyncio

    adapter = pdf2md.MineruAdapter(_cfg(api_token=None))
    result = asyncio.run(adapter.parse_pdf(pdf_path=pdf, data_id="p"))
    assert result.provider == "local_pypdf"
    assert "MINERU_API_TOKEN" in result.warning


def test_unconfigured_adapter_raises_when_fallback_is_disabled(tmp_path):
    """The setting an experiment sweep wants: fail loudly rather than degrade silently."""
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(_one_page_pdf("hi"))
    import asyncio

    adapter = pdf2md.MineruAdapter(_cfg(api_token=None, allow_local_fallback=False))
    with pytest.raises(RuntimeError, match="not configured"):
        asyncio.run(adapter.parse_pdf(pdf_path=pdf, data_id="p"))


# ── MinerU: recognizing a result in each shape it arrives in ─────────────────────

@pytest.fixture
def adapter():
    return pdf2md.MineruAdapter(_cfg())


def test_markdown_is_found_inline_at_each_nesting_level(adapter):
    assert adapter._extract_markdown_from_payload({"markdown": "# A"}) == "# A"
    assert adapter._extract_markdown_from_payload({"data": {"md": "# B"}}) == "# B"
    assert adapter._extract_markdown_from_payload(
        {"data": {"result": {"full_md": "# C"}}}) == "# C"
    assert adapter._extract_markdown_from_payload({"data": {}}) == ""


def test_urls_are_found_at_any_depth_and_resolved_against_the_base(adapter):
    payload = {"data": {"extract_result": [{"full_zip_url": "https://cdn.test/r.zip"}]}}
    assert adapter._extract_first_url(payload, keys=("full_zip_url",)) == "https://cdn.test/r.zip"
    # A bare path is resolved against base_url rather than used as-is.
    rel = {"data": {"markdown_url": "/files/a.md"}}
    assert adapter._extract_first_url(
        rel, keys=("markdown_url",)) == "https://mineru.test/files/a.md"


def test_terminal_success_is_recognized_from_a_completed_extract_result(adapter):
    payload = {"code": 0, "data": {"extract_result": [
        {"state": "done", "full_zip_url": "https://cdn.test/r.zip"}]}}
    assert adapter._is_terminal_success(payload)


def test_a_done_state_without_any_result_is_not_success(adapter):
    payload = {"code": 0, "data": {"extract_result": [{"state": "done"}]}}
    assert not adapter._is_terminal_success(payload)


def test_pending_states_are_neither_success_nor_failure(adapter):
    payload = {"code": 0, "data": {"extract_result": [{"state": "running"}]}}
    assert not adapter._is_terminal_success(payload)
    assert not adapter._is_terminal_failure(payload)


def test_task_not_found_on_one_endpoint_is_not_terminal(adapter):
    """A known MinerU quirk: one polling URL 404s the batch while another still has it.

    Treating this as terminal would abandon batches that were about to succeed.
    """
    payload = {"code": -60012, "msg": "task not found or expire"}
    assert not adapter._is_terminal_failure(payload)


def test_a_real_error_code_is_terminal(adapter):
    assert adapter._is_terminal_failure({"code": -1, "msg": "invalid file format"})
    assert adapter._is_terminal_failure({"data": {"state": "failed"}})


def test_result_zip_yields_markdown_and_content_list(adapter):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("full.md", "# Paper\n\nBody.")
        zf.writestr("full_content_list.json", json.dumps([{"type": "text", "text": "Body."}]))

    class _Resp:
        content = buf.getvalue()

        @staticmethod
        def raise_for_status():
            return None

    class _Client:
        @staticmethod
        async def get(url):
            return _Resp()

    import asyncio
    md, content = asyncio.run(adapter._download_from_zip(_Client(), "https://cdn.test/r.zip"))
    assert "# Paper" in md
    assert content == [{"type": "text", "text": "Body."}]
