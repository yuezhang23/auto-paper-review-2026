"""
PDF → Markdown (markdown conversion, and the full-text related papers).

Two backends behind one function, :func:`convert_pdf_to_markdown`:

* **MinerU** (`https://mineru.net`) — a hosted document-parsing API. Upload the PDF to a
  pre-signed URL, poll the batch until it finishes, then pull the markdown (and MinerU's
  structured ``content_list``) from whichever field or zip the response happens to carry.
  This replaced a vendored copy of DeepSeek-OCR: same job, but an HTTP call instead of a
  GPU, vLLM and ~7 GB of model weights, so the pipeline runs anywhere.
* **Local pypdf** — the PDF's own text layer, with section headings recognized by shape.

The local backend is a *fallback*, not an equal: it is used when MinerU has no token
configured, and when a MinerU call fails, so a missing key degrades the run instead of
ending it. Every fallback is recorded in :attr:`PdfParseResult.warning` and logged, because
silently returning worse markdown under the same function name is how a quality regression
becomes invisible. Set ``MINERU_ALLOW_LOCAL_FALLBACK=0`` to make failures raise instead.

Heading promotion matters more than it looks. the section splitter's splitter keys on ``##``, so a text
layer dumped verbatim would parse as one giant section and every downstream stage would see
a paper with no structure. :func:`promote_headings` is therefore shared with the dashboard's
parse window rather than duplicated there — a second copy would drift, and the two would
disagree about what counts as a section.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from paperlib import config

logger = logging.getLogger(__name__)


# ══ the shared result type ════════════════════════════════════════════════════════

@dataclass
class PdfParseResult:
    """One converted PDF, plus enough provenance to tell how it was converted."""

    markdown: str
    #: MinerU's structured block list, when the backend produced one. ``None`` from the
    #: local backend, which has no notion of blocks.
    content_list: list[dict[str, Any]] | None = None
    #: ``mineru_v4`` or ``local_pypdf`` — which backend actually produced the markdown.
    provider: str = "local_pypdf"
    batch_id: str | None = None
    raw_result: dict[str, Any] | None = None
    #: Set when the result is a degraded fallback, explaining why.
    warning: str | None = None


# ══ local backend — the PDF's own text layer ══════════════════════════════════════

#: Section titles that appear unnumbered in nearly every paper.
_NAMED_SECTIONS = (
    r"abstract|introduction|related\s*work|background|preliminaries|methods?|methodology|"
    r"approach|experiments?|experimental\s*setup|results?|evaluation|discussion|limitations|"
    r"conclusions?|references|bibliography|acknowledge?ments?|appendix|ethics\s*statement|"
    r"reproducibility\s*statement|broader\s*impacts?"
)
_RE_NAMED = re.compile(rf"^(?:\d{{1,2}}\.?\s+)?({_NAMED_SECTIONS})$", re.IGNORECASE)
_RE_NUMBERED = re.compile(r"^\d{1,2}\.?\s+[A-Z][^.!?]{2,70}$")
_RE_SUBNUMBERED = re.compile(r"^\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\.?\s+[A-Za-z][^.!?]{2,70}$")
_RE_APPENDIX_LETTER = re.compile(r"^[A-H]\.?\s+[A-Z][^.!?]{2,70}$")
_RE_ALLCAPS = re.compile(r"^(?:\d{1,2}\.?\s+)?[A-Z][A-Z0-9 \-:&/']{2,60}$")
#: The ICLR/NeurIPS line-number gutter, extracted as a column of bare integers.
_RE_GUTTER = re.compile(r"^\d{1,4}$")


def promote_headings(text: str) -> str:
    """Mark the section headings a PDF's text layer leaves as ordinary lines.

    A PDF carries no markdown, so the section splitter's splitter — which keys on ``##`` — would see the
    whole paper as one section. Papers are formulaic enough that their headings can be
    recognized by shape: a number then a capitalized phrase, a small-caps title, or one of
    the standard unnumbered names. Anything not recognized simply stays body text, so the
    worst case is the single-section fallback we would have had anyway.
    """
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or _RE_GUTTER.match(s):
            continue  # blank, or a line-number from the review template's gutter
        if s.startswith("#"):
            out.append(" " + s)  # '#' is literal here — don't let it become a heading
        elif _RE_NAMED.match(s) or _RE_NUMBERED.match(s) or _RE_APPENDIX_LETTER.match(s):
            out.append(f"## {s}")
        elif _RE_SUBNUMBERED.match(s):
            out.append(f"### {s}")
        elif _RE_ALLCAPS.match(s) and len(s.split()) <= 8:
            out.append(f"## {s}")
        else:
            out.append(line)
    return "\n".join(out)


def parse_pdf_locally(pdf_bytes: bytes, *, warning: str | None = None) -> PdfParseResult:
    """Read the PDF's text layer and promote its headings. No network, no API key.

    Only digital-native PDFs carry a usable text layer; a scanned one yields almost nothing
    here, which is what MinerU is actually for.
    """
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    markdown = promote_headings("\n\n".join(p for p in pages if p))
    return PdfParseResult(
        markdown=markdown, provider="local_pypdf", warning=warning,
    )


# ══ MinerU backend ════════════════════════════════════════════════════════════════

@dataclass
class MineruConfig:
    base_url: str
    api_token: str | None
    model_version: str
    upload_endpoint: str
    poll_endpoint_templates: list[str]
    poll_interval_seconds: float
    poll_timeout_seconds: int
    allow_local_fallback: bool

    @classmethod
    def from_env(cls) -> "MineruConfig":
        """Build from :mod:`paperlib.config`, read at call time.

        Read at call time rather than import time so a test — or an experiment arm's
        ``arm_environment`` block — can point one run at a different endpoint.
        """
        return cls(
            base_url=config.MINERU_BASE_URL,
            api_token=config.MINERU_API_TOKEN or None,
            model_version=config.MINERU_MODEL_VERSION,
            upload_endpoint=config.MINERU_UPLOAD_ENDPOINT,
            poll_endpoint_templates=list(config.MINERU_POLL_ENDPOINTS),
            poll_interval_seconds=config.MINERU_POLL_INTERVAL_SECONDS,
            poll_timeout_seconds=config.MINERU_POLL_TIMEOUT_SECONDS,
            allow_local_fallback=config.MINERU_ALLOW_LOCAL_FALLBACK,
        )


class MineruAdapter:
    """MinerU v4 client: apply for an upload URL → PUT the bytes → poll → collect markdown.

    The response shape is defensively handled throughout — markdown may arrive inline, behind
    a URL, or only inside a result zip, and the batch-status payload nests differently
    depending on which polling endpoint answers. Each extractor therefore searches a few
    known key spellings rather than assuming one.
    """

    def __init__(self, cfg: MineruConfig):
        self.cfg = cfg

    @property
    def configured(self) -> bool:
        return bool(self.cfg.api_token and self.cfg.base_url)

    async def parse_pdf(self, *, pdf_path: Path, data_id: str) -> PdfParseResult:
        pdf_bytes = Path(pdf_path).read_bytes()
        if not self.configured:
            if not self.cfg.allow_local_fallback:
                raise RuntimeError(
                    "MinerU is not configured (set MINERU_API_TOKEN) and "
                    "MINERU_ALLOW_LOCAL_FALLBACK is off."
                )
            return parse_pdf_locally(
                pdf_bytes,
                warning="MINERU_API_TOKEN is not set; used the local pypdf text layer.",
            )
        try:
            return await self._parse_via_mineru(
                pdf_path=Path(pdf_path), pdf_bytes=pdf_bytes, data_id=data_id,
            )
        except Exception as exc:  # noqa: BLE001 — any failure degrades to the local backend
            if not self.cfg.allow_local_fallback:
                raise RuntimeError(f"MinerU parse failed and fallback is disabled: {exc}") from exc
            return parse_pdf_locally(
                pdf_bytes,
                warning=(
                    f"MinerU parse failed; used the local pypdf text layer. "
                    f"reason={type(exc).__name__}: {exc}"
                ),
            )

    # ── the call itself ───────────────────────────────────────────────────────────
    async def _parse_via_mineru(
        self, *, pdf_path: Path, pdf_bytes: bytes, data_id: str,
    ) -> PdfParseResult:
        import httpx

        assert self.cfg.api_token is not None
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_token}",
        }
        payload = {
            "files": [{"name": pdf_path.name, "data_id": data_id}],
            "model_version": self.cfg.model_version,
        }
        upload_url = self._build_url(self.cfg.upload_endpoint)
        timeout = max(20, int(self.cfg.poll_timeout_seconds))

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(upload_url, headers=headers, json=payload)
            response.raise_for_status()
            apply_result = response.json()
            if int(apply_result.get("code", -1)) != 0:
                raise RuntimeError(f"MinerU apply upload URL failed: {apply_result}")

            data = apply_result.get("data") or {}
            batch_id = str(data.get("batch_id") or "").strip() or None
            urls = data.get("file_urls")
            if not isinstance(urls, list) or not urls:
                raise RuntimeError(f"MinerU response missing file_urls: {apply_result}")

            for url in urls:
                if not isinstance(url, str) or not url.strip():
                    raise RuntimeError(f"Invalid upload URL in MinerU response: {url!r}")
                put_resp = await client.put(url, content=pdf_bytes)
                if put_resp.status_code != 200:
                    raise RuntimeError(f"MinerU upload failed ({put_resp.status_code}) for {url}")

            if not batch_id:
                raise RuntimeError("MinerU response missing batch_id")

            raw_result = await self._poll_batch_result(
                client=client, batch_id=batch_id, apply_payload=apply_result,
            )
            markdown, content_list = await self._extract_outputs(
                client=client, payload=raw_result,
            )
            if not markdown.strip():
                raise RuntimeError("MinerU returned empty markdown result")

        return PdfParseResult(
            markdown=markdown,
            content_list=content_list,
            provider="mineru_v4",
            batch_id=batch_id,
            raw_result=raw_result,
        )

    async def _poll_batch_result(
        self, *, client, batch_id: str, apply_payload: dict[str, Any],
    ) -> dict[str, Any]:
        loop = asyncio.get_event_loop()
        deadline = loop.time() + max(30, int(self.cfg.poll_timeout_seconds))
        last_payload: dict[str, Any] | None = None
        status_urls = self._build_status_urls(batch_id=batch_id, apply_payload=apply_payload)
        if not status_urls:
            raise RuntimeError("No MinerU status polling URL available")

        while loop.time() < deadline:
            for status_url in status_urls:
                try:
                    resp = await client.get(
                        status_url,
                        headers={"Authorization": f"Bearer {self.cfg.api_token}"},
                    )
                except Exception:  # noqa: BLE001 — try the next candidate URL
                    continue
                # 5xx is transient and 404 means "this spelling of the endpoint is wrong",
                # not "the batch is gone" — another candidate URL may still answer.
                if resp.status_code >= 500 or resp.status_code == 404:
                    continue
                payload = self._safe_json(resp)
                if not isinstance(payload, dict):
                    continue
                last_payload = payload
                if self._is_terminal_success(payload):
                    return payload
                if self._is_terminal_failure(payload):
                    raise RuntimeError(
                        f"MinerU batch failed: {json.dumps(payload, ensure_ascii=False)}"
                    )
            await asyncio.sleep(max(0.8, float(self.cfg.poll_interval_seconds)))

        if last_payload is not None:
            raise TimeoutError(
                f"MinerU batch polling timeout: batch_id={batch_id}, "
                f"last={json.dumps(last_payload, ensure_ascii=False)}"
            )
        raise TimeoutError(f"MinerU batch polling timeout without payload: batch_id={batch_id}")

    # ── pulling markdown out of whatever shape came back ──────────────────────────
    async def _extract_outputs(
        self, *, client, payload: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]] | None]:
        markdown = self._extract_markdown_from_payload(payload)
        content_list = self._extract_content_list_from_payload(payload)

        md_url = self._extract_first_url(
            payload, keys=("markdown_url", "md_url", "full_md_url", "full_md"),
        )
        if not markdown and md_url:
            markdown = await self._download_text(client, md_url)

        content_url = self._extract_first_url(
            payload, keys=("content_list_url", "content_list_json_url", "content_list_json"),
        )
        if content_list is None and content_url:
            content_list = await self._download_json_list(client, content_url)

        zip_url = self._extract_first_url(
            payload, keys=("full_zip_url", "zip_url", "result_zip_url", "download_url"),
        )
        if zip_url and (not markdown or content_list is None):
            md_from_zip, content_from_zip = await self._download_from_zip(client, zip_url)
            if not markdown and md_from_zip:
                markdown = md_from_zip
            if content_list is None and content_from_zip is not None:
                content_list = content_from_zip

        if not markdown:
            nested = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            files = nested.get("files") if isinstance(nested, dict) else None
            if isinstance(files, list):
                md_parts: list[str] = []
                for item in files:
                    if not isinstance(item, dict):
                        continue
                    for key in ("markdown", "md", "full_md"):
                        value = item.get(key)
                        if isinstance(value, str) and value.strip():
                            md_parts.append(value.strip())
                markdown = "\n\n---\n\n".join(md_parts)

        return markdown or "", content_list

    def _extract_markdown_from_payload(self, payload: dict[str, Any]) -> str:
        for data in self._candidate_dicts(payload, deep=True):
            for key in ("markdown", "md", "full_md", "full_markdown"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    def _extract_content_list_from_payload(
        self, payload: dict[str, Any],
    ) -> list[dict[str, Any]] | None:
        for data in self._candidate_dicts(payload, deep=False):
            for key in ("content_list", "content_list_json", "mineru_content_list"):
                value = data.get(key)
                if isinstance(value, list):
                    return [row for row in value if isinstance(row, dict)]
        return None

    @staticmethod
    def _candidate_dicts(payload: dict[str, Any], *, deep: bool) -> list[dict[str, Any]]:
        """``payload``, ``payload["data"]`` and (when ``deep``) ``…["data"]["result"]``."""
        out: list[dict[str, Any]] = []
        if not isinstance(payload, dict):
            return out
        out.append(payload)
        data = payload.get("data")
        if isinstance(data, dict):
            out.append(data)
            result = data.get("result")
            if deep and isinstance(result, dict):
                out.append(result)
        return out

    def _extract_first_url(self, payload: dict[str, Any], *, keys: tuple[str, ...]) -> str | None:
        """Breadth-first search for the first of ``keys`` holding a non-empty string."""
        queue: list[Any] = [payload]
        while queue:
            current = queue.pop(0)
            if isinstance(current, dict):
                for key, value in current.items():
                    if key in keys and isinstance(value, str) and value.strip():
                        return self._resolve_possible_url(value)
                    if isinstance(value, (dict, list)):
                        queue.append(value)
            elif isinstance(current, list):
                queue.extend(current)
        return None

    @staticmethod
    async def _download_text(client, url: str) -> str:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.text

    async def _download_json_list(self, client, url: str) -> list[dict[str, Any]] | None:
        resp = await client.get(url)
        resp.raise_for_status()
        payload = self._safe_json(resp, allow_list=True)
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        return None

    @staticmethod
    async def _download_from_zip(client, url: str) -> tuple[str, list[dict[str, Any]] | None]:
        """MinerU's result zip: every ``.md`` concatenated, plus ``*_content_list.json``."""
        resp = await client.get(url)
        resp.raise_for_status()
        markdown_parts: list[str] = []
        content_list: list[dict[str, Any]] | None = None
        with zipfile.ZipFile(BytesIO(resp.content), "r") as zf:
            for name in zf.namelist():
                lower = name.lower()
                if lower.endswith(".md"):
                    try:
                        markdown_parts.append(zf.read(name).decode("utf-8", errors="ignore"))
                    except Exception:  # noqa: BLE001 — one unreadable member is not fatal
                        continue
                if lower.endswith("_content_list.json") and content_list is None:
                    try:
                        payload = json.loads(zf.read(name).decode("utf-8", errors="ignore"))
                    except Exception:  # noqa: BLE001
                        payload = None
                    if isinstance(payload, list):
                        content_list = [row for row in payload if isinstance(row, dict)]
        joined = "\n\n---\n\n".join(p.strip() for p in markdown_parts if p.strip())
        return joined, content_list

    # ── status-URL construction and terminal-state detection ─────────────────────
    def _build_status_urls(self, *, batch_id: str, apply_payload: dict[str, Any]) -> list[str]:
        urls: list[str] = []

        def add(value: str | None) -> None:
            if not value:
                return
            resolved = self._resolve_possible_url(value)
            if resolved and resolved not in urls:
                urls.append(resolved)

        data = apply_payload.get("data") if isinstance(apply_payload.get("data"), dict) else {}
        if isinstance(data, dict):
            for key in ("status_url", "result_url", "batch_status_url", "batch_result_url"):
                raw = data.get(key)
                if isinstance(raw, str):
                    add(raw)
        for template in self.cfg.poll_endpoint_templates:
            if "{batch_id}" not in template:
                continue
            add(template.format(batch_id=batch_id))
        return urls

    def _is_terminal_success(self, payload: dict[str, Any]) -> bool:
        if self._extract_markdown_from_payload(payload):
            return True
        if self._extract_state(payload) in _DONE_STATES:
            return True
        if payload.get("code") != 0:
            return False
        data = payload.get("data")
        if not isinstance(data, dict):
            return False
        if data.get("full_zip_url") or data.get("markdown") or data.get("md"):
            return True
        extract_result = data.get("extract_result")
        if isinstance(extract_result, list):
            for item in extract_result:
                if not isinstance(item, dict):
                    continue
                if str(item.get("state") or "").strip().lower() not in _DONE_STATES:
                    continue
                if any(item.get(k) for k in _RESULT_KEYS):
                    return True
        return False

    def _is_terminal_failure(self, payload: dict[str, Any]) -> bool:
        if self._extract_state(payload) in {"failed", "error", "aborted"}:
            return True
        code = payload.get("code")
        if isinstance(code, int) and code != 0:
            msg = str(payload.get("msg") or payload.get("message") or "").lower()
            # MinerU may return "task not found or expire" on one polling endpoint while
            # another still has valid progress for the same batch. Treat that known pattern
            # as non-terminal so the caller keeps polling the other URLs.
            if code == -60012 and ("task not found" in msg or "expire" in msg):
                return False
            if msg and "processing" not in msg and "running" not in msg:
                return True
        return False

    def _extract_state(self, payload: dict[str, Any]) -> str:
        for item in self._candidate_dicts(payload, deep=True):
            for key in ("state", "status", "task_state", "batch_state"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().lower()
        return ""

    # ── URL helpers ──────────────────────────────────────────────────────────────
    def _build_url(self, endpoint: str) -> str:
        return f"{self.cfg.base_url.rstrip('/')}/{endpoint.lstrip('/')}"

    def _resolve_possible_url(self, value: str) -> str:
        token = str(value or "").strip()
        if not token:
            return ""
        if token.startswith(("http://", "https://")):
            return token
        return self._build_url(token)

    @staticmethod
    def _safe_json(response, *, allow_list: bool = False):
        try:
            payload = response.json()
        except Exception:  # noqa: BLE001 — a non-JSON body is just "not an answer yet"
            return None
        if isinstance(payload, dict) or (allow_list and isinstance(payload, list)):
            return payload
        return None


_DONE_STATES = {"done", "completed", "success", "succeeded", "finished"}
_RESULT_KEYS = (
    "full_zip_url", "zip_url", "result_zip_url",
    "markdown_url", "md_url", "full_md_url", "markdown", "md",
)


# ══ the public, synchronous entry point ═══════════════════════════════════════════

def _run_async(coro):
    """Run ``coro`` to completion from synchronous code, including a worker thread.

    The pipeline is synchronous and thread-parallel, so the common path is a plain
    ``asyncio.run``. The private-loop branch only matters if a caller ever drives the
    pipeline from inside an event loop, where ``asyncio.run`` would raise.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def convert_pdf_to_markdown(
    paper_id: str,
    pdf_path,
    output_dir=None,
) -> tuple[str, PdfParseResult]:
    """Convert one PDF to markdown. Returns ``(markdown, result)``.

    Tries MinerU, falls back to the local text layer (see the module docstring). When
    ``output_dir`` is given the markdown is written there as ``<paper_id>.md`` — a plain
    sidecar for inspection, independent of the stage cache.
    """
    pdf_path = Path(pdf_path)
    adapter = MineruAdapter(MineruConfig.from_env())
    result = _run_async(adapter.parse_pdf(pdf_path=pdf_path, data_id=str(paper_id)))

    if result.warning:
        logger.warning("[pdf2md] %s: %s", paper_id, result.warning)
    logger.info(
        "[pdf2md] %s: %s produced %d chars",
        paper_id, result.provider, len(result.markdown),
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{paper_id}.md").write_text(result.markdown, encoding="utf-8")

    return result.markdown, result
