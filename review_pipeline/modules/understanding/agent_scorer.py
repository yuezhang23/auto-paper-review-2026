"""Stage 9b, ``agents`` backend — one autonomous agent per dimension, run in parallel.

Every agent is configured entirely from ``.claude/agents/score-<dimension>.md``: its model, its
tool grant, its hooks, its skills, and the recipe deciding which sections of the paper it is
shown. This module contributes no judgement of its own — it renders each agent's context, runs
the requested agents concurrently on the Claude Agent SDK, and audits what comes back. Changing
how a dimension is scored is a markdown edit; see that directory's README.

**This is not the default backend.** ``scorer_grounded`` is, and ``docs/scoring-redesign.md``
records the measurement behind that: rendering seven per-dimension contexts costs about 5x the
input of one shared context, for tailoring that was 62-81% byte-identical anyway. This backend
exists for two things the single-context one structurally cannot do:

1. **Per-dimension context as an experimental variable.** ``--agent-variant fullraw`` renders
   every agent the identical full paper; ``default`` tailors. Both are one flag apart on the
   same code path, so the cost of tailoring is measurable rather than argued about.
2. **Genuinely per-dimension tool use.** Only ``originality`` and ``contextualization`` need
   prior-art lookups. Here they can have web access while the other five cannot — in one shared
   context, any tool grant is a grant to every dimension at once.

Scoring a **subset** of dimensions is where this backend is cheaper than the default: one
dimension costs one agent, where ``grounded`` re-sends the whole paper regardless. That makes it
the right backend for iterating on a single dimension's rubric.

Contamination control is layered, because the ground truth is on disk in
``data/metadata_300.json`` and a contaminated score is worse than no score — nothing downstream
can detect it. Filesystem tools are absent from every allowlist, listed in ``disallowed_tools``,
denied by ``can_use_tool``, and denied again by the ``block_fs`` hook. Web calls mentioning
OpenReview are denied by ``block_openreview``. ``AskUserQuestion`` is auto-resolved, since no
human is watching a batch run.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence, TypedDict

from claude_agent_sdk import (
    ClaudeAgentOptions,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    create_sdk_mcp_server,
    query,
    tool,
)

from review_pipeline.infra import config
from review_pipeline.infra.clients import agent_sdk_target
from review_pipeline.infra.tools import DIMENSIONS, SCORE_SCALE_GUIDE, _DIMENSION_DESCRIPTIONS
from review_pipeline.modules.shared.utils import build_related_work_context
from review_pipeline.modules.understanding import agent_defs, context as ctx_mod
from review_pipeline.modules.understanding import ledger as ledger_mod
from review_pipeline.modules.understanding.agent_defs import AgentDef
from review_pipeline.modules.understanding.rubric import DIMENSION_ANCHORS

logger = logging.getLogger(__name__)

PROMPT_VERSION = "agents.v2"

#: Human-readable dimension names, for logs and printed summaries.
DIMENSION_LABELS = {
    "originality": "Originality",
    "importance_of_research_question": "Importance of Research Question",
    "claims_well_supported": "Claims Well Supported",
    "soundness_of_experiments": "Soundness of Experiments",
    "clarity_of_writing": "Clarity of Writing",
    "value_to_research_community": "Value to Research Community",
    "contextualization_relative_to_prior_work": "Contextualization Relative to Prior Work",
}


class DimensionEntry(TypedDict):
    rationale: str
    score: int


# ── vendor / budget knobs ──────────────────────────────────────────────────────────
# The orchestration always runs on the Claude Agent SDK; only the model behind the agents
# changes. DeepSeek is the default, routed through clients.py to its Anthropic-compatible
# endpoint. `SCORE_AGENT_VENDOR=anthropic` runs Claude natively.
def _vendor_target(vendor_name: str | None = None) -> tuple[str, str, dict[str, str]]:
    """``(vendor, model, env)`` for the SDK, honouring env overrides."""
    name = vendor_name or os.getenv("SCORE_AGENT_VENDOR", "deepseek")
    model, env = agent_sdk_target(name)
    if os.getenv("SCORE_DIMENSION_MODEL"):
        model = os.getenv("SCORE_DIMENSION_MODEL") or model
    return name, model, env


def _concurrency() -> int:
    return max(1, int(os.getenv("SCORE_AGENT_CONCURRENCY", "4")))


def _max_budget_usd(agent_env: dict[str, str]) -> float | None:
    """Hard per-agent ceiling, or None.

    The CLI prices tokens at *Anthropic* rates regardless of which endpoint it is pointed at,
    so on a non-Anthropic vendor a small cap trips almost immediately and kills agents before
    they submit. Default it off there (turns and web scoping already bound spend) and on for
    native Anthropic. An explicit SCORE_MAX_BUDGET_USD always wins; 0 disables.
    """
    raw = os.getenv("SCORE_MAX_BUDGET_USD")
    if raw is None:
        return None if agent_env else 0.20
    value = float(raw)
    return value if value > 0 else None


# ── hooks: run the declared .claude/hooks/ scripts ─────────────────────────────────
def _hook_runner(script: Path):
    """Wrap a hook script as an SDK PreToolUse callback.

    The scripts speak Claude Code's own command-hook protocol — PreToolUse event JSON on stdin,
    an optional decision on stdout — so each file works both here and as a ``settings.json``
    hook, and can be tested standalone with ``echo '{...}' | python block_web.py``. Keeping one
    protocol means the guards are not reimplemented per call site.

    Failures fail *open* with a warning. A guard that crashes should not wedge a scoring run;
    the guards that matter for contamination are also enforced through ``can_use_tool`` and
    ``disallowed_tools``, so this is the third layer, not the only one.
    """

    async def run_hook(input_data: Any, tool_use_id: str | None, ctx: Any) -> dict:
        event = {
            "hook_event_name": "PreToolUse",
            "tool_name": (input_data or {}).get("tool_name", ""),
            "tool_input": (input_data or {}).get("tool_input", {}),
            "tool_use_id": tool_use_id or "",
        }
        try:
            proc = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, str(script)],
                input=json.dumps(event),
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("[agent_scorer] hook %s failed to run: %s", script.name, exc)
            return {}
        out = (proc.stdout or "").strip()
        if not out:
            return {}
        try:
            decision = json.loads(out)
        except json.JSONDecodeError:
            logger.warning("[agent_scorer] hook %s emitted non-JSON: %.120s", script.name, out)
            return {}
        spec = decision.get("hookSpecificOutput", {})
        if spec.get("permissionDecision") == "deny":
            logger.info("[agent_scorer] %s denied %s", script.stem, event["tool_name"])
        return decision

    return run_hook


def _build_hooks(agent: AgentDef) -> dict[str, list[HookMatcher]]:
    runners = [_hook_runner(path) for path in agent.hook_scripts]
    if not runners:
        return {}
    return {"PreToolUse": [HookMatcher(matcher=None, hooks=runners)]}


async def _gate_tool(tool_name: str, input_data: dict, ctx: Any):
    """``can_use_tool``: auto-resolve AskUserQuestion, hard-deny filesystem/shell."""
    if tool_name == "AskUserQuestion":
        questions = input_data.get("questions", [])
        summary = (
            "; ".join(q.get("question", "") for q in questions)
            if isinstance(questions, list) else str(questions)
        )
        logger.info("[agent_scorer] AskUserQuestion auto-resolved (no human present): %s", summary)
        return PermissionResultDeny(
            message=(
                "No human reviewer is available. Resolve the uncertainty yourself using your "
                "best expert judgment, state the assumption in your rationale, and continue to "
                "a final score."
            )
        )
    if tool_name in agent_defs.FS_TOOLS:
        return PermissionResultDeny(
            message="Filesystem/shell access is disabled for scoring agents."
        )
    return PermissionResultAllow(updated_input=input_data)


# ── the submit tool ────────────────────────────────────────────────────────────────
def _make_recorder(want_citations: bool):
    """Per-run MCP server exposing ``submit_score``; returns ``(server, holder)``.

    The parameter order in the description is load-bearing and matches
    ``tools.grounded_score_tool``: ids, then the rationale that reads them, then the number the
    rationale implies. Both backends therefore elicit judgments in the same order, which is what
    makes their scores comparable rather than merely similarly shaped.
    """
    holder: dict[str, Any] = {}

    if want_citations:
        description = (
            "Record your FINAL judgment for this single dimension. Emit the fields in this "
            "order: `cited_record_ids` (the evidence ledger ids this rests on — never invent "
            "one; empty list if the ledger carries nothing relevant), then `rationale`, then "
            "`score`. Write the rationale BEFORE choosing the score, and let the score follow "
            "from it. Call this exactly once; produce no other final output."
        )
        schema: dict[str, Any] = {"cited_record_ids": list, "rationale": str, "score": int}
    else:
        description = (
            "Record your FINAL rationale and integer score (1-10) for this single dimension. "
            "Write the rationale FIRST, then choose the score that follows from it. Call this "
            "exactly once; produce no other final output."
        )
        schema = {"rationale": str, "score": int}

    @tool("submit_score", description, schema)
    async def submit_score(args: dict) -> dict:
        holder["rationale"] = str(args.get("rationale", "")).strip()
        ids = args.get("cited_record_ids") or []
        holder["cited_record_ids"] = (
            [str(i).strip() for i in ids if str(i).strip()] if isinstance(ids, list) else []
        )
        try:
            holder["score"] = max(1, min(10, int(args.get("score"))))
        except (TypeError, ValueError):
            holder["score"] = None
        return {"content": [{"type": "text", "text": "Score recorded. You may stop now."}]}

    server = create_sdk_mcp_server(name="score", version="2.0.0", tools=[submit_score])
    return server, holder


# ── prompts ────────────────────────────────────────────────────────────────────────
_SYSTEM_FRAME = """\
You are a meticulous, world-class peer reviewer for top ML/CS venues (NeurIPS, ICML, ICLR, \
ACL, CVPR). You are evaluating ONE paper on EXACTLY ONE quality dimension. Ignore every other \
dimension — each is scored by a separate reviewer, and double-counting a flaw across dimensions \
destroys the point of scoring them apart.

  Dimension : {label}  (key: {key})
  Measures  : {desc}

{scale}

Anchors for THIS dimension:
{anchors}

{body}

Procedure:
1. Read the paper text and any evidence supplied in the user message.
2. Load the `{skill}` skill and apply its criteria and calibration guidance.
3. Ground every judgment in concrete evidence — named sections, tables, claims, baselines, \
numbers.{ledger_clause}
4. {web_clause}
5. You MUST NOT look up or rely on this paper's peer reviews, ratings, rebuttals, meta-review \
or accept/reject decision — especially on OpenReview. Score on merits only.
6. If something is genuinely ambiguous you may use AskUserQuestion; when no answer comes back, \
resolve it yourself with expert judgment, note the assumption, and proceed.
7. Write the evidence-grounded rationale FIRST, then choose the integer score (1-10) the \
rationale implies. Never pick the number first.
8. Finish by calling `submit_score` exactly once."""

_LEDGER_CLAUSE = (
    " An evidence ledger is provided: every record was extracted from this paper and its quote "
    "verified character-for-character against the source. Cite record ids inline as [E007] and "
    "name them in `cited_record_ids`. Never invent an id. Records marked [UNVERIFIED QUOTE] "
    "could not be located — treat them with suspicion. Records of kind 'absence' state what the "
    "paper does NOT contain and were each corroborated against the full text."
)

_WEB_ON = (
    "You MAY use WebSearch/WebFetch to verify prior art, novelty, or context. Spend searches on "
    "the specific mechanism rather than the general area, and report an inconclusive search as "
    "inconclusive rather than letting it stand in for a verdict."
)
_WEB_OFF = (
    "Base your judgment solely on the material provided below. Web access is disabled for this "
    "dimension; if the evidence is insufficient, say so and use the band the scale reserves for "
    "that rather than speculating."
)

_STUB_NOTE = (
    "Sections shown as '[not shown in full — …]' EXIST in the paper but were not included in "
    "your context. Do not treat them as missing content and do not penalize the paper for them; "
    "the ledger records named in each stub stand in for it. The paper card lists the complete "
    "section outline, so you can always see what the paper contains."
)


def build_system_prompt(agent: AgentDef) -> str:
    """The agent's system prompt: shared frame, injected anchors, then the file's own body.

    The scale and the anchors are injected from ``tools.SCORE_SCALE_GUIDE`` and
    ``rubric.DIMENSION_ANCHORS`` rather than written into the markdown, so both backends use
    identical wording. An earlier version of this system had the scale stated twice, in
    ``tools.py`` and in the rubric skill, with different bands and nothing deciding which won.
    """
    skill = agent.skills[0] if agent.skills else "paper-quality-rubric"
    return _SYSTEM_FRAME.format(
        label=DIMENSION_LABELS[agent.dimension],
        key=agent.dimension,
        desc=_DIMENSION_DESCRIPTIONS[agent.dimension],
        scale=SCORE_SCALE_GUIDE,
        anchors=DIMENSION_ANCHORS[agent.dimension],
        body=agent.prompt,
        skill=skill,
        ledger_clause=_LEDGER_CLAUSE if agent.ledger else "",
        web_clause=_WEB_ON if agent.allow_web else _WEB_OFF,
    )


def build_user_prompt(
    agent: AgentDef,
    paper_sections: dict,
    ledger: dict,
    summaries: dict | None,
) -> str:
    """This agent's context, in the order both backends use: card, body, related work, ledger.

    Long stable material first and the short varying instruction last — the lost-in-the-middle
    mitigation and the shape a prefix cache wants, which happen to agree.
    """
    parts: list[str] = []
    if agent.paper_card:
        parts.append(ctx_mod.paper_card(paper_sections))
    body = ctx_mod.render_body(paper_sections, ledger if agent.ledger else {}, agent.sections)
    if body.strip():
        parts += ["=== PAPER ===", body]
        if "[not shown in full" in body:
            parts.append(_STUB_NOTE)
    if agent.related_work:
        related = build_related_work_context(summaries or {}).strip()
        if related:
            parts.append(related)
    if agent.ledger:
        parts += ["=== EVIDENCE LEDGER ===", ledger_mod.format_ledger(ledger)]
        pointers = ", ".join(ledger_mod.relevant_ids(ledger, agent.dimension)) or "(none)"
        parts.append(
            f"Ledger records the extractor tagged for {agent.dimension}: {pointers}. This is a "
            "pointer list, not a filter — evidence bearing on your dimension routinely sits in "
            "records tagged for another."
        )
    parts.append(
        f'Now evaluate "{DIMENSION_LABELS[agent.dimension]}" and call submit_score exactly once.'
    )
    return "\n\n".join(parts)


async def _single_user_msg(text: str):
    """One-shot streaming-input prompt.

    ``can_use_tool`` requires streaming mode, so the prompt must be an AsyncIterable of message
    dicts rather than a plain string. Yielding one user message and returning closes the input
    stream, so the agent runs to completion and stops.
    """
    yield {
        "type": "user",
        "message": {"role": "user", "content": text},
        "parent_tool_use_id": None,
        "session_id": "default",
    }


# ── running one agent ──────────────────────────────────────────────────────────────
def _options(agent: AgentDef, server, model: str, env: dict[str, str]) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        model=model if agent.model in ("", "inherit") else agent.model,
        cwd=str(agent_defs.REPO_ROOT),
        setting_sources=["project"],       # discovers .claude/skills/
        skills="all",
        mcp_servers={"score": server},
        allowed_tools=agent.allowed_tools,
        disallowed_tools=sorted(agent_defs.FS_TOOLS),
        can_use_tool=_gate_tool,
        hooks=_build_hooks(agent),
        permission_mode="default",
        max_turns=agent.max_turns,
        max_budget_usd=_max_budget_usd(env),
        effort=agent.effort,
        env=env,
        system_prompt=build_system_prompt(agent),
    )


def _usage_tokens(msg: ResultMessage) -> dict[str, int]:
    """Token counts from a ResultMessage.

    Tokens rather than dollars: the CLI prices everything at Anthropic rates whatever endpoint
    it is pointed at, so a dollar figure on DeepSeek is Anthropic pricing applied to another
    vendor's tokens. Tokens are the vendor-invariant currency, and input tokens are what the
    tailoring-versus-one-context question is actually about.
    """
    usage = msg.usage or {}
    def _n(*keys: str) -> int:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)):
                return int(value)
        return 0
    cache_read = _n("cache_read_input_tokens")
    cache_write = _n("cache_creation_input_tokens")
    plain = _n("input_tokens")
    return {
        "input_tokens": plain,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
        "billed_input_tokens": plain + cache_write + cache_read,
        "output_tokens": _n("output_tokens"),
    }


async def _run_one(
    agent: AgentDef,
    user_prompt: str,
    model: str,
    env: dict[str, str],
    sem: asyncio.Semaphore,
) -> dict:
    """Run one dimension agent to completion. Never raises — a failed dimension is reported."""
    label = DIMENSION_LABELS[agent.dimension]
    telemetry: dict[str, Any] = {
        "dimension": agent.dimension,
        "agent": agent.name,
        "variant": agent.variant,
        "web": agent.allow_web,
        "context_chars": len(user_prompt),
        "cost_usd": 0.0,
        "num_turns": 0,
        "duration_ms": 0,
        "error": None,
    }
    async with sem:
        server, holder = _make_recorder(want_citations=agent.ledger)
        opts = _options(agent, server, model, env)
        try:
            async for msg in query(prompt=_single_user_msg(user_prompt), options=opts):
                if isinstance(msg, ResultMessage):
                    telemetry["cost_usd"] = msg.total_cost_usd or 0.0
                    telemetry["num_turns"] = msg.num_turns
                    telemetry["duration_ms"] = msg.duration_ms
                    telemetry.update(_usage_tokens(msg))
                    if msg.is_error:
                        telemetry["error"] = f"cli error (subtype={msg.subtype})"
                    if not holder.get("rationale"):
                        # The agent may have been cut off by the turn or budget cap before it
                        # called submit_score. Try to recover a verdict from its final text.
                        _recover(holder, msg.result or "")
        except Exception as exc:  # noqa: BLE001 — one dimension must not kill the batch
            logger.warning("[agent_scorer] %s agent failed: %s", agent.dimension, exc)
            telemetry["error"] = f"{type(exc).__name__}: {exc}"

    score = holder.get("score")
    telemetry["submitted"] = score is not None
    if score is None:
        logger.warning("[agent_scorer] %s produced no score", agent.dimension)
    logger.info(
        "[agent_scorer] %-42s %s  (%d turns, %s ctx chars, $%.4f%s)",
        label, f"{score}/10" if score is not None else "NO SCORE",
        telemetry["num_turns"], f"{telemetry['context_chars']:,}", telemetry["cost_usd"],
        ", web" if agent.allow_web else "",
    )
    return {
        "score": score,
        "rationale": holder.get("rationale") or "",
        "cited_record_ids": holder.get("cited_record_ids") or [],
        "telemetry": telemetry,
    }


def _recover(holder: dict, text: str) -> None:
    """Best-effort ``{rationale, score}`` from a free-text final message."""
    obj = _extract_json_obj(text)
    if isinstance(obj, dict) and "score" in obj:
        holder.setdefault("rationale", str(obj.get("rationale", "")).strip())
        try:
            holder.setdefault("score", max(1, min(10, int(obj["score"]))))
        except (TypeError, ValueError):
            pass


def _extract_json_obj(text: str):
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


# ── audit ──────────────────────────────────────────────────────────────────────────
def _audit(dim: str, result: dict, ledger: dict) -> dict:
    """Resolve an agent's citations against the ledger.

    Same audit the ``grounded`` backend applies, so ``grounded: false`` means the same thing in
    both artifacts. An ungrounded score is *reported*, never silently rewritten — clamping it
    toward 5 would be an untested intervention on the very metric being compared.
    """
    known = {r["id"]: r for r in (ledger or {}).get("records", [])}
    cited = list(result.get("cited_record_ids") or [])
    resolved = [i for i in cited if i in known]
    verified = [i for i in resolved if known[i].get("quote_verified") is not False]
    score = result.get("score")
    missing = score is None
    return {
        "rationale": result.get("rationale") or "(agent produced no rationale)",
        "score": 5 if missing else int(score),
        "cited_record_ids": cited,
        "resolved_ids": resolved,
        "invented_ids": [i for i in cited if i not in known],
        "grounded": bool(verified),
        # Explicit so a consumer can drop defaulted dimensions instead of averaging them in.
        "defaulted": missing,
    }


def _needs_ledger(agents: dict[str, AgentDef]) -> bool:
    return any(a.ledger for a in agents.values())


# ── public API ─────────────────────────────────────────────────────────────────────
def score_paper_agents(
    paper_sections: dict,
    summaries: dict,
    vendor: Any,
    paper_md: str = "",
    ledger: dict | None = None,
    dimensions: Sequence[str] | None = None,
    variant: str = "default",
    agent_vendor: str | None = None,
) -> tuple[dict, dict, dict, dict]:
    """``(scores, judgments, ledger, run_info)`` — one agent per requested dimension, in parallel.

    ``scores`` keeps the ``{dim: {rationale, score}}`` shape every consumer expects, restricted
    to the requested dimensions. ``judgments`` adds the citation audit per dimension, and
    ``run_info`` carries the per-agent telemetry plus the configuration fingerprint that makes
    two runs comparable — necessary here because the control plane is markdown, so a prompt can
    change with no Python diff and no git sha difference in the code.

    ``vendor`` is the ordinary ``LLMVendor`` and is used only to build the evidence ledger
    (Pass A). The dimension agents themselves run on the Agent SDK against
    ``SCORE_AGENT_VENDOR`` — pass ``agent_vendor`` to override.
    """
    agents = agent_defs.load_agents(dimensions, variant=variant)
    dims = list(agents.keys())
    vendor_name, model, env = _vendor_target(agent_vendor)

    if ledger is None and _needs_ledger(agents):
        if not paper_md:
            raise ValueError(
                "paper_md is required to build the evidence ledger. Pass ledger=… to reuse one, "
                "or select the 'noledger' agent variant to score without it."
            )
        ledger = ledger_mod.build_ledger(paper_md, paper_sections, vendor)
    ledger = ledger or {"records": [], "stats": {}, "prompt_version": None}

    prompts = {
        dim: build_user_prompt(agent, paper_sections, ledger, summaries)
        for dim, agent in agents.items()
    }
    logger.info(
        "[agent_scorer] %d agent(s) on %s/%s (variant=%s, concurrency=%d); contexts: %s",
        len(dims), vendor_name, model, variant, _concurrency(),
        ", ".join(f"{d.split('_')[0]}={len(p):,}" for d, p in prompts.items()),
    )

    async def _run_all() -> list[dict]:
        sem = asyncio.Semaphore(_concurrency())
        return await asyncio.gather(*(
            _run_one(agents[dim], prompts[dim], model, env, sem) for dim in dims
        ))

    results = asyncio.run(_run_all())
    by_dim = dict(zip(dims, results))

    judgments = {dim: _audit(dim, by_dim[dim], ledger) for dim in dims}
    scores = {d: {"rationale": j["rationale"], "score": j["score"]} for d, j in judgments.items()}

    telemetry = [by_dim[dim]["telemetry"] for dim in dims]
    paper_chars = sum(len(s.get("raw") or "") for s in paper_sections.get("sections", []))
    total_ctx = sum(t["context_chars"] for t in telemetry)
    billed_in = sum(int(t.get("billed_input_tokens", 0) or 0) for t in telemetry)
    run_info = {
        "backend": "agents",
        "prompt_version": PROMPT_VERSION,
        "variant": variant,
        "dimensions": dims,
        "agent_vendor": vendor_name,
        "agent_model": model,
        "concurrency": _concurrency(),
        # On a non-Anthropic vendor the CLI still prices at Anthropic rates, so label the
        # figure honestly rather than quoting it as the real bill.
        "cost_basis": "native" if not env else "anthropic-cli-estimate",
        "total_cost_usd": round(sum(float(t["cost_usd"] or 0.0) for t in telemetry), 4),
        "total_billed_input_tokens": billed_in,
        "total_output_tokens": sum(int(t.get("output_tokens", 0) or 0) for t in telemetry),
        "total_context_chars": total_ctx,
        "paper_chars": paper_chars,
        # The redesign doc's headline metric: how many times over the paper was re-sent. One
        # agent per dimension makes this ~len(dims) by construction; `grounded` makes it ~1.
        "context_duplication_ratio": round(total_ctx / paper_chars, 2) if paper_chars else None,
        "n_defaulted": sum(1 for j in judgments.values() if j["defaulted"]),
        "n_grounded": sum(1 for j in judgments.values() if j["grounded"]),
        "n_invented_ids": sum(len(j["invented_ids"]) for j in judgments.values()),
        "ledger_stats": ledger.get("stats", {}),
        "agents": {dim: agents[dim].fingerprint() for dim in dims},
        "section_disposition": {
            dim: ctx_mod.describe_disposition(paper_sections, agents[dim].sections)
            for dim in dims
        },
        "telemetry": telemetry,
    }

    logger.info(
        "[agent_scorer] done: %d/%d scored, %d grounded, %d invented ids, %.2fx paper "
        "duplication, $%.4f (%s)",
        len(dims) - run_info["n_defaulted"], len(dims), run_info["n_grounded"],
        run_info["n_invented_ids"], run_info["context_duplication_ratio"] or 0.0,
        run_info["total_cost_usd"], run_info["cost_basis"],
    )
    return scores, judgments, ledger, run_info


def write_run_log(path: str | Path, paper_id: str | None, run_info: dict) -> None:
    """Append one JSON-lines record per paper, next to the main output.

    JSONL so batch runs accumulate rather than clobber. Cost logs previously defaulted to a
    path relative to cwd and were written into a git-ignored directory, which is why none ever
    survived; callers should pass a path inside the results tree.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"paper_id": paper_id, **run_info}, ensure_ascii=False) + "\n")
    logger.info("[agent_scorer] run log appended -> %s", p)


def describe_plan(
    paper_sections: dict,
    dimensions: Sequence[str] | None = None,
    variant: str = "default",
) -> dict:
    """What a run *would* do, without spending anything — for ``--dry-run``.

    Reports each agent's rendered context size and section disposition, so a sweep can be
    checked for "is this agent even being shown the experiments?" before it is paid for.
    """
    agents = agent_defs.load_agents(dimensions, variant=variant)
    vendor_name, model, env = _vendor_target()
    paper_chars = sum(len(s.get("raw") or "") for s in paper_sections.get("sections", []))
    plan: dict[str, Any] = {
        "variant": variant,
        "agent_vendor": vendor_name,
        "agent_model": model,
        "needs_ledger": _needs_ledger(agents),
        "paper_chars": paper_chars,
        "roles_present": ctx_mod.section_role_counts(paper_sections),
        "agents": {},
    }
    total = 0
    for dim, agent in agents.items():
        body = ctx_mod.render_body(paper_sections, {}, agent.sections)
        total += len(body)
        plan["agents"][dim] = {
            **agent.fingerprint(),
            "body_chars": len(body),
            "disposition": ctx_mod.describe_disposition(paper_sections, agent.sections),
        }
    plan["total_body_chars"] = total
    plan["context_duplication_ratio"] = round(total / paper_chars, 2) if paper_chars else None
    return plan
