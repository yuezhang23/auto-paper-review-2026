"""Every tunable the review pipeline reads, and the default it falls back to.

Values come from the environment — a ``.env`` at the repo root is loaded first — so pointing
the pipeline at a different vendor, model or cache never needs a code edit.

**Routing an LLM call** is three independent choices, and they are easy to confuse:

``LLM_VENDOR``
    Which *SDK and protocol* to speak: ``openai`` (OpenAI-compatible Chat Completions) or
    ``anthropic`` (native Messages API). This decides which client object gets built.
``LLM_BASE_URL`` + ``LLM_MODEL`` + ``LLM_API_KEY``
    *Where* the call goes and *what* answers it. Any OpenAI-compatible endpoint works with
    no code change — DeepSeek, OpenAI, OpenRouter, Together, Groq, Fireworks, Mistral, xAI,
    or a local vLLM / Ollama / LM Studio server.
``LLM_PROVIDER``
    Which vendor *dialect* to use for reasoning parameters inside the OpenAI-compatible
    path. It never changes the endpoint — it only shapes the chain-of-thought request, and
    gates it under ``LLM_THINKING=auto``.

**Precedence**, lowest to highest:

1. the defaults in this file;
2. ``LLM_*`` in the environment — the global default for every stage;
3. ``LLM_<STAGE>_*`` in the environment — one stage routed elsewhere (see :data:`LLM_STAGES`);
4. :func:`apply_llm_overrides` at runtime, from the CLI flags in ``main.py``.

Per-stage environment variables outrank runtime overrides on purpose: a stage deliberately
pinned to its own endpoint should not be dragged along by a global flag.

**Configured elsewhere, deliberately.** the scoring agents read ``SCORE_*`` variables
in ``modules/understanding/scorer.py`` and ``infra/clients.agent_sdk_target()``, beside the
code that acts on them.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _flag(name: str, default: str) -> str:
    """Read an enumerated option, so ``" Auto"`` and ``"auto"`` mean the same thing."""
    return os.getenv(name, default).strip().lower()


# ── credentials ───────────────────────────────────────────────────────────────────

#: Native Anthropic key — the Claude client, ``LLM_VENDOR=anthropic``, and the dimension scoring
#: agents when they run on Anthropic instead of DeepSeek.
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

#: DeepSeek key. Doubles as the fallback for ``LLM_API_KEY``, so a DeepSeek-only ``.env``
#: needs nothing else set.
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")

#: Moonshot/Kimi credentials, read under Moonshot's own variable name.
KIMI_API_KEY: str = os.getenv("MOONSHOT_API_KEY", "")
QWEN_API_KEY: str = os.getenv("DASHSCOPE_API_KEY", "")


#: Tavily search key (retrieval, Stage 4a).
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

#: MinerU token — the PDF → markdown service (markdown conversion). **Optional**: with no token the
#: pipeline falls back to reading the PDF's own text layer locally, which costs nothing and
#: needs no network but only works on digital-native PDFs. See :data:`MINERU_ALLOW_LOCAL_FALLBACK`.
MINERU_API_TOKEN: str = os.getenv("MINERU_API_TOKEN", "")


# ── markdown conversion: PDF → markdown ──────────────────────────────────────────────────────
# Only reached when the input is a PDF or an arXiv ID. The common path — feeding the
# pipeline a ``.md`` file — never touches any of this.

MINERU_BASE_URL: str = os.getenv("MINERU_BASE_URL", "https://mineru.net")

#: Which MinerU extraction model to request. ``vlm`` is the document-understanding model;
#: ``pipeline`` is the faster, less accurate classical stack.
MINERU_MODEL_VERSION: str = os.getenv("MINERU_MODEL_VERSION", "vlm")

#: Where to apply for a pre-signed upload URL, and where to poll the resulting batch.
#: Both are settable because MinerU has moved these paths between API versions, and a
#: pinned path in code would mean a code edit to follow it.
MINERU_UPLOAD_ENDPOINT: str = os.getenv(
    "MINERU_UPLOAD_ENDPOINT", "/api/v4/file-urls/batch",
)

#: Candidate status URLs, tried in order until one answers; ``{batch_id}`` is substituted.
#: A list rather than one path because a 404 from one spelling does not mean the batch is
#: gone — see ``pdf2md.MineruAdapter._poll_batch_result``.
MINERU_POLL_ENDPOINTS: tuple[str, ...] = tuple(
    p.strip() for p in os.getenv(
        "MINERU_POLL_ENDPOINTS",
        "/api/v4/extract-results/batch/{batch_id},/api/v4/extract/task/batch/{batch_id}",
    ).split(",") if p.strip()
)

MINERU_POLL_INTERVAL_SECONDS: float = float(os.getenv("MINERU_POLL_INTERVAL_SECONDS", "3"))

#: How long to wait for one PDF before giving up. A full paper is typically well under a
#: minute; the generous default covers a queued batch at busy times.
MINERU_POLL_TIMEOUT_SECONDS: int = int(os.getenv("MINERU_POLL_TIMEOUT_SECONDS", "600"))

#: Whether an unconfigured or failing MinerU degrades to the local pypdf text layer instead
#: of raising. Default on, so a missing token never ends a batch run. Turn it off when the
#: markdown quality matters more than completing the run — an experiment sweep, say, where a
#: silently degraded paper would enter the results as if it were comparable.
MINERU_ALLOW_LOCAL_FALLBACK: bool = _flag("MINERU_ALLOW_LOCAL_FALLBACK", "1") not in {
    "0", "false", "no", "off",
}

# ── models ────────────────────────────────────────────────────────────────────────

#: Claude model for the native Anthropic path and for the scorer under
#: ``SCORE_AGENT_VENDOR=anthropic``.
CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
GPT4_MODEL: str = os.getenv("GPT_MODEL", "gpt-5")

#: DeepSeek model and endpoint. Also the fallbacks for ``LLM_MODEL`` / ``LLM_BASE_URL``.
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

#: Moonshot/Kimi model and endpoint. ``api.moonshot.ai`` is the international host; the
#: mainland host is ``https://api.moonshot.cn/v1`` and the two do not accept each other's
#: keys, so this is the setting to change when authentication fails against a valid key.
KIMI_MODEL: str = os.getenv("KIMI_MODEL", "kimi-k3")
KIMI_BASE_URL: str = os.getenv("KIMI_BASE_URL", "https://api.moonshot.ai/v1")
#: Alibaba Qwen model and endpoint, over DashScope's OpenAI-compatible mode. As with Kimi
#: there are two hosts — ``dashscope-intl`` (international) and ``dashscope`` (mainland) —
#: and a key issued for one is rejected by the other.
QWEN_MODEL: str = os.getenv("QWEN_MODEL", "qwen3.8-max")
QWEN_BASE_URL: str = os.getenv(
    "QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
)


# ── the default LLM route ─────────────────────────────────────────────────────────

#: Which SDK and protocol the LLM stages speak.
#:
#: ``openai``    OpenAI-compatible Chat Completions — DeepSeek, OpenAI, vLLM, Ollama, …
#: ``anthropic`` native Anthropic Messages API, on ``ANTHROPIC_API_KEY`` + ``CLAUDE_MODEL``
#:
#: Distinct from :data:`LLM_PROVIDER`, which only shapes reasoning params *within* the
#: OpenAI-compatible path. Default: ``openai``.
LLM_VENDOR: str = _flag("LLM_VENDOR", "openai")

#: Which vendor dialect to use for reasoning parameters. Not an endpoint — see
#: :data:`LLM_THINKING`. Default: ``deepseek``.
LLM_PROVIDER: str = _flag("LLM_PROVIDER", "deepseek")

#: Credentials, endpoint and model for the OpenAI-compatible path. Each falls back to its
#: ``DEEPSEEK_*`` equivalent, so setups predating these variables keep working unchanged.
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "") or DEEPSEEK_API_KEY
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "") or DEEPSEEK_BASE_URL
LLM_MODEL: str = os.getenv("LLM_MODEL", "") or DEEPSEEK_MODEL

#: Whether to request chain-of-thought.
#:
#: ``auto`` request it only from providers listed in :data:`LLM_THINKING_PROVIDERS`
#: ``on``   always request it — reasoning-capable models only
#: ``off``  never request it
#:
#: Default: ``auto``, which is the safe setting: a provider that does not understand the
#: reasoning parameters is never sent them.
LLM_THINKING: str = _flag("LLM_THINKING", "auto")

#: Output-token ceiling, overriding whatever a stage asks for. Empty (the default) means the
#: call site's own value stands.
#:
#: This exists for reasoning models, which spend part of the output budget thinking before
#: they answer: ``kimi-k3`` returns 700+ ``reasoning_tokens`` on a trivial prompt, all of it
#: charged against ``max_tokens``, so a budget sized for a non-reasoning model truncates the
#: answer rather than the reasoning.
LLM_MAX_TOKENS: str = os.getenv("LLM_MAX_TOKENS", "")

#: Per-request timeout in seconds. Empty means the OpenAI SDK default, which is a 600s read
#: timeout with 2 automatic retries — so a slow vendor fails after ~30 minutes per call
#: having produced nothing. Raise it for models that think for minutes before answering.
LLM_TIMEOUT: str = os.getenv("LLM_TIMEOUT", "")

#: The providers ``auto`` trusts with DeepSeek/OpenAI-style reasoning parameters.
#: Comma-separated. Default: ``deepseek,openai``.
LLM_THINKING_PROVIDERS: set[str] = {
    p.strip().lower()
    for p in os.getenv("LLM_THINKING_PROVIDERS", "deepseek,openai").split(",")
    if p.strip()
}


# ── per-stage LLM routes ──────────────────────────────────────────────────────────

#: The pipeline stages that issue OpenAI-compatible LLM calls, named as in ``infra/tools.py``.
#:
#: Each can be routed independently with ``LLM_<STAGE>_PROVIDER`` / ``_API_KEY`` /
#: ``_BASE_URL`` / ``_MODEL`` / ``_THINKING`` / ``_MAX_TOKENS`` / ``_TIMEOUT``; anything unset
#: inherits the ``LLM_*`` default above. Setting ``LLM_REVIEW_MODEL`` and
#: ``LLM_REVIEW_BASE_URL``, for instance, moves only the review stage to another vendor and
#: leaves the other five where they are.
LLM_STAGES: tuple[str, ...] = ("query", "relevance", "plan", "summary", "review", "score")


def apply_llm_overrides(
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    thinking: str | None = None,
    vendor: str | None = None,
    anthropic_api_key: str | None = None,
) -> None:
    """Override the global LLM default at runtime — the CLI flags in ``main.py``.

    Empty and ``None`` arguments are ignored, so a caller can pass every flag it has and let
    the unset ones fall through. ``vendor`` selects the SDK and ``anthropic_api_key`` the
    native-Claude key; the rest tune the OpenAI-compatible path.

    Per-stage ``LLM_<STAGE>_*`` environment variables still win over anything set here — see
    :func:`llm_stage_settings`.

    This mutates module-level globals, so it is not safe to call concurrently with differing
    values; ``experiments/common/driver.py`` calls it once per paper for exactly that reason.
    """
    global LLM_PROVIDER, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_THINKING
    global LLM_VENDOR, ANTHROPIC_API_KEY
    if provider:
        LLM_PROVIDER = provider.strip().lower()
    if api_key:
        LLM_API_KEY = api_key
    if base_url:
        LLM_BASE_URL = base_url
    if model:
        LLM_MODEL = model
    if thinking:
        LLM_THINKING = thinking.strip().lower()
    if vendor:
        LLM_VENDOR = vendor.strip().lower()
    if anthropic_api_key:
        ANTHROPIC_API_KEY = anthropic_api_key


def llm_stage_settings(stage: str) -> dict[str, str]:
    """Resolve every routing field for one stage.

    Every field reads ``LLM_<STAGE>_*`` first and falls back to the global default, so a
    stage only needs an override for the fields it actually wants to move. The globals are
    read at call time, so a runtime :func:`apply_llm_overrides` is honoured.

    ``max_tokens`` and ``timeout`` come back as strings, empty when unset — the caller's own
    value stands in that case, and only an explicit setting overrides it.
    """
    s = stage.upper()
    return {
        "provider": _flag(f"LLM_{s}_PROVIDER", "") or LLM_PROVIDER,
        "api_key": os.getenv(f"LLM_{s}_API_KEY", "") or LLM_API_KEY,
        "base_url": os.getenv(f"LLM_{s}_BASE_URL", "") or LLM_BASE_URL,
        "model": os.getenv(f"LLM_{s}_MODEL", "") or LLM_MODEL,
        "thinking": _flag(f"LLM_{s}_THINKING", "") or LLM_THINKING,
        "max_tokens": os.getenv(f"LLM_{s}_MAX_TOKENS", "") or LLM_MAX_TOKENS,
        "timeout": os.getenv(f"LLM_{s}_TIMEOUT", "") or LLM_TIMEOUT,
    }


# ── paths ─────────────────────────────────────────────────────────────────────────

#: Where :class:`infra.cache.StageCache` keeps one file per stage per paper. The default
#: lives under ``/tmp`` and does not survive a reboot; ``main.py`` mirrors every stage to
#: ``step_outputs/`` so a wipe costs no API calls.
CACHE_DIR: Path = Path(os.getenv("REVIEWER_CACHE_DIR", "/tmp/paper_reviewer_cache"))


# ── retrieval: how much related work to look for ───────────────────────────────────

#: How many generated queries actually reach Tavily (Stage 4a). The query tool can emit up
#: to 20 and each one is a Tavily call, so this bounds the stage's cost. The highest-priority
#: queries — methodology and target problem — are ordered first, so the cap keeps them.
NUM_SEARCH_QUERIES: int = int(os.getenv("NUM_SEARCH_QUERIES", "10"))

#: Results requested per Tavily query.
MAX_TAVILY_RESULTS: int = int(os.getenv("MAX_TAVILY_RESULTS", "5"))

#: Ceiling on the candidate pool that reaches metadata fetch and relevance ranking
#: (Stages 5-6). Across all queries Tavily can return 80+ unique arXiv hits, and scoring
#: that many in one relevance call overflows the model's output: the tool-call JSON is
#: truncated and ``json.loads`` fails with "Unterminated string". Keep the top N by Tavily
#: relevance and rank those.
MAX_RELATED_CANDIDATES: int = int(os.getenv("MAX_RELATED_CANDIDATES", "30"))

#: Ceiling on the paper's *own* arXiv-id references entering that pool (Stage 4b). Cited
#: references are the paper's baselines — the strongest novelty signal — so they fill the
#: pool first and Tavily takes the remaining slots. A paper can cite 50+ arXiv works, so
#: this is what keeps the merged pool bounded. They enter ordered by how prominently the paper
#: discusses them (``references.rank_cited_by_prominence``), not alphabetically by first author.
#:
#: Raised from 15 alongside the larger pool, deliberately: the prominence ordering is a
#: heuristic resting on best-effort author-year matching, and on paper 546 it swaps five works
#: — promoting HELENE and GaLore, but also demoting LoRA, which is plainly relevant. The
#: ordering is better motivated than alphabetical-by-first-author, but it is not good enough to
#: be trusted with a tight cut. The real protection is cutting fewer works: at 18, a paper with
#: 21 cited arXiv references loses 3 rather than 6.
MAX_CITED_REFERENCES: int = int(os.getenv("MAX_CITED_REFERENCES", "18"))

#: Slots reserved for Tavily before cited references may claim any. Under the previous
#: arithmetic (15 cited out of a 20-slot pool) search was left 5 candidates — and search is the
#: only source that can surface work the authors did not already cite, which is the one thing a
#: novelty judgement most needs. Cited work still fills whatever Tavily does not use.
MIN_TAVILY_CANDIDATES: int = int(os.getenv("MIN_TAVILY_CANDIDATES", "12"))

#: How many related papers survive relevance ranking (Stage 6) into ``ranked_papers``.
TOP_K_RELATED: int = int(os.getenv("TOP_K_RELATED", "10"))

#: The same cap for callers of ``relevance.rank_papers()`` that pass no ``top_k`` of their
#: own. retrieval always passes :data:`TOP_K_RELATED`; this is kept separate so tuning the
#: pipeline's related-work set does not move every other caller's default.
TOP_K_PAPERS: int = int(os.getenv("TOP_K_PAPERS", "10"))

#: Largest share of the final ranked set that may be cited references, ``0.0``-``1.0``.
#: Cited baselines tend to score as highly relevant, so without this the whole top-K could
#: be work the paper already cites — wasting the Tavily search entirely. Relaxed only when
#: Tavily under-delivers, so the related-work set keeps its size. Default ``0.6``: cited
#: references take at most 60% of the slots.
MAX_CITED_RATIO: float = float(os.getenv("MAX_CITED_RATIO", "0.6"))

#: Venue whose reviewing standards the review and scoring prompts are written against.
DEFAULT_VENUE: str = os.getenv("DEFAULT_VENUE", "ICLR")

#: Related papers that get full-text treatment rather than abstract-only (Stage 7). Each one
#: is a PDF download, and under ``--skip-ocr-related`` an OCR pass as well.
MAX_FULL_TEXT_PAPERS: int = int(os.getenv("MAX_FULL_TEXT_PAPERS", "5"))


# ── concurrency ───────────────────────────────────────────────────────────────────
# All three are tuned to API rate limits rather than to local CPU. Raising one trades
# wall-clock time for 429s.

#: Parallel Tavily searches in Stage 4a. The free tier allows 1 req/s — keep this ≤ 4.
TAVILY_SEARCH_WORKERS: int = int(os.getenv("TAVILY_SEARCH_WORKERS", "4"))

#: Parallel related-paper summaries within one paper (Stage 8), against the DeepSeek
#: requests-per-minute limit. Keep this ≤ 8.
SUMMARY_WORKERS: int = int(os.getenv("SUMMARY_WORKERS", "6"))

#: Papers processed in parallel in batch mode. Each paper is roughly 17 DeepSeek calls, and
#: this multiplies :data:`SUMMARY_WORKERS`, so keep it ≤ 3.
PIPELINE_WORKERS: int = int(os.getenv("PIPELINE_WORKERS", "3"))
