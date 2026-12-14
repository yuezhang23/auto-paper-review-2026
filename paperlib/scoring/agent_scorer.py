"""Dimension scoring, ``agents`` backend — one autonomous agent per dimension, in parallel.

Every agent is configured entirely from ``.claude/scoring-agents/score-<dimension>.md``: its
model, its tool grant, its hooks, its skills, and the recipe deciding which sections of the
paper it is shown. This module contributes no judgement of its own — it renders each agent's
context, runs the requested agents concurrently on the Claude Agent SDK, and audits what comes
back. Changing how a dimension is scored is a markdown edit; see that directory's README.

Two halves, in this order:

1. **The control plane** — parsing those markdown files into :class:`AgentDef` records
   (frontmatter schema, ablation variants, the hook and tool policy each agent gets). This was
   a separate ``agent_defs`` module; it had exactly one consumer, the half below, and reading
   the definitions apart from acting on them meant neither file could be understood alone.
2. **The dispatcher** — building each agent's prompt, running it, recovering a verdict, and
   auditing its citations through the shared :func:`ledger.audit_citations`.

**This is not the default backend.** ``grounded`` (inline in ``scorer.py``) is, and
``docs/scoring-redesign.md``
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
import re
import subprocess
import sys
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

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

from paperlib.clients import agent_sdk_target
from paperlib.tools import DIMENSION_DESCRIPTIONS, DIMENSIONS, SCORE_SCALE_GUIDE
from paperlib.utils import build_related_work_context
from paperlib.scoring import context as ctx_mod
from paperlib.scoring import ledger as ledger_mod
from paperlib.scoring.rubric import DIMENSION_ANCHORS, SectionRole

logger = logging.getLogger(__name__)

PROMPT_VERSION = "agents.v2"


# ══ The control plane — `.claude/scoring-agents/*.md` → AgentDef ═══════════════════════════
#
# Merged in from a separate `agent_defs` module: it existed only for this dispatcher, and
# loading the definitions and acting on them is one concern — the backend *is* the control
# plane plus the runner. Nothing below decides how a dimension is scored; that is a
# markdown edit. See `.claude/scoring-agents/README.md` for the frontmatter schema.

#: True repo root — ``paperlib/scoring/agent_scorer.py`` → two parents up. ``paperlib/`` is a
#: top-level package, sibling to ``research/`` and ``saas/`` (both reference it), so this lands
#: directly on the repo root without crossing into either half. The control plane is at
#: ``<repo>/.claude/``, alongside the skills the Agent SDK discovers via
#: ``setting_sources=["project"]``.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: **Deliberately not ``.claude/agents/``.** Claude Code globs that directory and loads every
#: ``*.md`` in it as one of its own subagents, and its frontmatter schema is not ours: it reads
#: ``name``/``description``/``tools``/``model`` and ignores ``dimension``, ``skills``,
#: ``max_turns``, ``effort``, ``context`` and — the dangerous one — ``hooks``. So the same seven
#: files described one thing to this loader and another to Claude Code, which read ``tools: []``
#: as "unrestricted" and attached no hooks at all. The five no-web dimensions became
#: interactively invocable agents holding filesystem tools with no ``block_fs``, one directory
#: away from the human reviews in ``data/metadata_300.json``.
#:
#: The pipeline itself was never exposed (scoring agents hold no ``Task`` tool, so they cannot
#: dispatch a subagent), but an interactive session in this repo was. Renaming the directory
#: retires the whole class: one file, one schema, one reader. ``skills/`` and ``hooks/`` stay
#: where they are because the SDK *does* need to discover those.
SCORING_AGENTS_DIR = REPO_ROOT / ".claude" / "scoring-agents"
AGENTS_DIR = SCORING_AGENTS_DIR  # legacy alias; prefer SCORING_AGENTS_DIR
HOOKS_DIR = REPO_ROOT / ".claude" / "hooks"
VARIANTS_FILE = SCORING_AGENTS_DIR / "variants.yaml"

#: Web tools are the only ones an agent definition may request. Everything else is either
#: granted unconditionally (``Skill``, ``TodoWrite``, the ``submit_score`` MCP tool) or denied
#: unconditionally (filesystem/shell — the human reviews are on disk in metadata_300.json).
GRANTABLE_TOOLS = frozenset({"WebSearch", "WebFetch"})

#: Always available, never declared.
ALWAYS_TOOLS = ("Skill", "TodoWrite", "mcp__score__submit_score")

#: Attached to every agent whether its frontmatter lists them or not. `block_openreview` keeps
#: agents off the paper's human reviews; `block_fs` keeps them off the answer key on disk.
#: Listing them in a file is documentation; you cannot opt out.
MANDATORY_HOOKS = ("block_openreview", "block_fs")

#: Attached to exactly those agents with no web grant, and *removed* from those with one —
#: derived from ``allow_web`` rather than read from frontmatter. The README and CLAUDE.md always
#: described it as automatic, but it used to arrive only because all five no-web files happened
#: to list it by hand, and two things went wrong. A new agent that omitted it silently got no web
#: guard while the docs said it was covered. And ``variants.yaml``'s ``allweb`` arm, which sets
#: ``tools`` and never touches ``hooks``, granted WebSearch/WebFetch to five agents that kept the
#: hook denying every web call — so the arm measured ``default`` with wasted turns.
WEB_BLOCK_HOOK = "block_web"

#: Denied at the SDK level in addition to the `block_fs` hook. Belt and braces: an allowlist is
#: configuration, a PreToolUse deny is enforcement, and the thing being protected is the
#: ground-truth scores this pipeline exists to predict.
FS_TOOLS = frozenset({
    "Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "NotebookRead",
    "Bash", "BashOutput", "KillShell", "Grep", "Glob", "ListDir",
})

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)


class AgentDefError(ValueError):
    """A malformed or missing agent definition. Always names the offending file."""


@dataclass(frozen=True)
class SectionRecipe:
    """How one agent's paper body is rendered, by section role.

    ``raw`` roles arrive in full. ``omit`` roles vanish. Everything else becomes a visible
    stub — heading, size, subheadings, and the ledger ids standing in for it — so the agent
    always sees the paper's complete table of contents and knows exactly what was withheld.
    """

    raw: frozenset[str] = frozenset()
    omit: frozenset[str] = frozenset()

    def disposition(self, role: SectionRole | str) -> str:
        """``"raw" | "omit" | "stub"`` for a section role."""
        if role in self.omit:
            return "omit"
        if role in self.raw:
            return "raw"
        return "stub"


@dataclass(frozen=True)
class AgentDef:
    """One dimension's scoring agent, as declared in ``.claude/scoring-agents/``."""

    name: str
    dimension: str
    description: str
    prompt: str                      # the file body — becomes the agent's system prompt
    source: Path
    variant: str = "default"

    model: str = "inherit"
    tools: tuple[str, ...] = ()      # web tools only; ALWAYS_TOOLS are added by the dispatcher
    hooks: tuple[str, ...] = MANDATORY_HOOKS
    skills: tuple[str, ...] = ()
    max_turns: int = 8
    effort: str = "low"

    paper_card: bool = True
    ledger: bool = True
    related_work: bool = False
    sections: SectionRecipe = field(default_factory=SectionRecipe)

    @property
    def allow_web(self) -> bool:
        return bool(self.tools)

    @property
    def allowed_tools(self) -> list[str]:
        return [*self.tools, *ALWAYS_TOOLS]

    @property
    def hook_scripts(self) -> list[Path]:
        """Resolved hook script paths, mandatory hooks first, de-duplicated.

        A declared hook with no script on disk is dropped with a warning rather than raising:
        losing an optional guard should not abort a scoring run, and the two guards that
        actually protect against contamination are validated at load time instead.

        :data:`WEB_BLOCK_HOOK` is decided here from :attr:`allow_web`, not taken from the
        frontmatter — an agent with no web grant always gets it, and an agent with one never
        does, however the file is written. See that constant for the two bugs this closes.
        """
        declared = [h for h in self.hooks if h != WEB_BLOCK_HOOK]
        web_guard = [] if self.allow_web else [WEB_BLOCK_HOOK]
        wanted: list[str] = [*MANDATORY_HOOKS, *web_guard, *declared]
        seen: set[str] = set()
        out: list[Path] = []
        for stem in wanted:
            if stem in seen:
                continue
            seen.add(stem)
            path = HOOKS_DIR / f"{stem}.py"
            if not path.exists():
                logger.warning("[agent_scorer] %s declares hook %r but %s does not exist",
                               self.name, stem, path)
                continue
            out.append(path)
        return out

    def fingerprint(self) -> dict[str, Any]:
        """The identity of this agent's configuration, for run manifests and cache keys.

        Everything that could change a score is in here; nothing that could not is. Two runs
        with equal fingerprints across all agents are comparable, which is the property an
        ablation study needs and the thing a git sha alone does not give you (the control
        plane is markdown, so a prompt can change without any Python changing).
        """
        return {
            "name": self.name,
            "variant": self.variant,
            "model": self.model,
            "tools": sorted(self.tools),
            "hooks": [p.stem for p in self.hook_scripts],
            "skills": sorted(self.skills),
            "max_turns": self.max_turns,
            "effort": self.effort,
            "paper_card": self.paper_card,
            "ledger": self.ledger,
            "related_work": self.related_work,
            "sections_raw": sorted(self.sections.raw),
            "sections_omit": sorted(self.sections.omit),
            "prompt_chars": len(self.prompt),
        }


# ── parsing ────────────────────────────────────────────────────────────────────────

def _as_tuple(value: Any, field_name: str, source: Path) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(str(v).strip() for v in value if str(v).strip())
    raise AgentDefError(
        f"{source.name}: {field_name} must be a list or string, "
        f"got {type(value).__name__}")


def _parse_hooks(value: Any, source: Path) -> tuple[str, ...]:
    """Accept ``hooks: [a, b]`` or ``hooks: {PreToolUse: [a, b]}``.

    Only PreToolUse is meaningful for these agents — every guard is a "should this tool call
    happen" decision — so the event key is accepted for readability and then flattened.
    """
    if isinstance(value, dict):
        out: list[str] = []
        for event, hooks in value.items():
            if str(event) != "PreToolUse":
                raise AgentDefError(
                    f"{source.name}: only PreToolUse hooks are supported, got {event!r}"
                )
            out.extend(_as_tuple(hooks, "hooks", source))
        return tuple(out)
    return _as_tuple(value, "hooks", source)


def _parse_sections(value: Any, source: Path) -> SectionRecipe:
    if value is None:
        raise AgentDefError(f"{source.name}: context.sections is required")
    if not isinstance(value, dict):
        raise AgentDefError(f"{source.name}: context.sections must be a mapping")
    raw = _as_tuple(value.get("raw"), "context.sections.raw", source)
    omit = _as_tuple(value.get("omit"), "context.sections.omit", source)
    if not raw and not omit:
        raise AgentDefError(f"{source.name}: context.sections.raw is empty — the agent would "
                            "see no paper text at all")
    overlap = set(raw) & set(omit)
    if overlap:
        raise AgentDefError(f"{source.name}: roles in both raw and omit: {sorted(overlap)}")
    return SectionRecipe(raw=frozenset(raw), omit=frozenset(omit))


def parse_agent_file(path: Path) -> AgentDef:
    """Parse one ``.claude/scoring-agents/score-*.md`` into an :class:`AgentDef`."""
    text = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)
    if not match:
        raise AgentDefError(f"{path.name}: no YAML frontmatter delimited by --- lines")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise AgentDefError(f"{path.name}: invalid YAML frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise AgentDefError(f"{path.name}: frontmatter must be a mapping")

    body = match.group(2).strip()
    if not body:
        raise AgentDefError(f"{path.name}: body is empty — there is no system prompt")

    dimension = str(meta.get("dimension") or "").strip()
    if dimension not in DIMENSIONS:
        raise AgentDefError(
            f"{path.name}: dimension {dimension!r} is not one of tools.DIMENSIONS. "
            f"Expected one of: {', '.join(DIMENSIONS)}"
        )

    tools = _as_tuple(meta.get("tools"), "tools", path)
    bad = set(tools) - GRANTABLE_TOOLS
    if bad:
        raise AgentDefError(
            f"{path.name}: tools may only name {sorted(GRANTABLE_TOOLS)}; got {sorted(bad)}. "
            "Filesystem and shell tools are denied unconditionally — a scoring agent that can "
            "read the repo can read the human reviews in data/metadata_300.json."
        )

    context = meta.get("context") or {}
    if not isinstance(context, dict):
        raise AgentDefError(f"{path.name}: context must be a mapping")

    # `score-originality.fullraw.md` → variant "fullraw"; `score-originality.md` → "default".
    stem_parts = path.stem.split(".")
    variant = stem_parts[1] if len(stem_parts) > 1 else "default"

    return AgentDef(
        name=str(meta.get("name") or path.stem).strip(),
        dimension=dimension,
        description=str(meta.get("description") or "").strip(),
        prompt=body,
        source=path,
        variant=variant,
        model=str(meta.get("model") or "inherit").strip(),
        tools=tools,
        hooks=_parse_hooks(meta.get("hooks"), path),
        skills=_as_tuple(meta.get("skills"), "skills", path),
        max_turns=max(1, int(meta.get("max_turns", 8))),
        effort=str(meta.get("effort") or "low").strip(),
        paper_card=bool(context.get("paper_card", True)),
        ledger=bool(context.get("ledger", True)),
        related_work=bool(context.get("related_work", False)),
        sections=_parse_sections(context.get("sections"), path),
    )


# ── variants ───────────────────────────────────────────────────────────────────────

#: Every role a section can be classified as. `sections_raw_all` needs the closed set, and
#: deriving it from `rubric.SectionRole` keeps it in step if the vocabulary grows.
ALL_ROLES: tuple[str, ...] = tuple(SectionRole.__args__)  # type: ignore[attr-defined]


@lru_cache(maxsize=1)
def load_variants() -> dict[str, dict[str, Any]]:
    """The transform table from ``.claude/scoring-agents/variants.yaml`` (empty if absent)."""
    if not VARIANTS_FILE.exists():
        return {}
    try:
        data = yaml.safe_load(VARIANTS_FILE.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise AgentDefError(f"variants.yaml: invalid YAML: {exc}") from exc
    variants = data.get("variants") or {}
    if not isinstance(variants, dict):
        raise AgentDefError("variants.yaml: 'variants' must be a mapping")
    return variants


def available_variants() -> list[str]:
    """Variant names selectable with ``--agent-variant``, including file-defined ones."""
    names = {"default", *load_variants().keys()}
    for path in _agent_files():
        parts = path.stem.split(".")
        if len(parts) > 1:
            names.add(parts[1])
    return sorted(names)


def apply_variant(agent: AgentDef, variant: str) -> AgentDef:
    """Apply a ``variants.yaml`` transform to one agent definition.

    Transforms are mechanical and apply to all 7 agents identically — that is what makes them
    a clean ablation. Anything needing per-dimension judgement belongs in a sibling
    ``score-<dim>.<variant>.md`` file, which :func:`load_agents` prefers over this.
    """
    if variant in ("", "default"):
        return agent
    spec = load_variants().get(variant)
    if spec is None:
        raise AgentDefError(
            f"unknown agent variant {variant!r}. Available: {', '.join(available_variants())}"
        )

    changes: dict[str, Any] = {"variant": variant}

    if spec.get("sections_omit_all"):
        changes["sections"] = SectionRecipe(raw=frozenset(), omit=frozenset(ALL_ROLES))
    elif spec.get("sections_raw_all"):
        changes["sections"] = SectionRecipe(raw=frozenset(ALL_ROLES), omit=frozenset())
    elif spec.get("stub_becomes_omit"):
        # Everything not explicitly raw is dropped instead of stubbed — the pre-redesign
        # behaviour, reproduced so its cost can be measured.
        changes["sections"] = SectionRecipe(
            raw=agent.sections.raw,
            omit=frozenset(ALL_ROLES) - agent.sections.raw,
        )

    for key in ("ledger", "related_work", "paper_card"):
        if key in spec:
            changes[key] = bool(spec[key])
    if "web" in spec:
        changes["tools"] = ("WebSearch", "WebFetch") if spec["web"] else ()
    if "effort" in spec:
        changes["effort"] = str(spec["effort"])
    if "max_turns" in spec:
        changes["max_turns"] = max(1, int(spec["max_turns"]))

    return replace(agent, **changes)


# ── registry ───────────────────────────────────────────────────────────────────────

def _agent_files() -> list[Path]:
    if not AGENTS_DIR.exists():
        raise AgentDefError(
            f"no agent control plane at {AGENTS_DIR}. The 'agents' scoring backend is "
            "configured entirely from .claude/scoring-agents/score-*.md; see that "
            "directory's README."
        )
    return sorted(AGENTS_DIR.glob("score-*.md"))


def load_agents(
    dimensions: Iterable[str] | None = None,
    variant: str = "default",
) -> dict[str, AgentDef]:
    """``{dimension: AgentDef}`` for the requested dimensions, in ``DIMENSIONS`` order.

    ``variant`` selects an ablation arm: a sibling ``score-<dim>.<variant>.md`` file is used
    where one exists, otherwise the default agent for that dimension with the ``variants.yaml``
    transform applied. Raises :class:`AgentDefError` if any requested dimension has no agent —
    silently scoring 6 of 7 dimensions would corrupt a comparison invisibly.
    """
    wanted = list(dimensions) if dimensions is not None else list(DIMENSIONS)
    unknown = [d for d in wanted if d not in DIMENSIONS]
    if unknown:
        raise AgentDefError(f"unknown dimension(s): {unknown}. Expected from tools.DIMENSIONS.")

    defaults: dict[str, AgentDef] = {}
    overrides: dict[str, AgentDef] = {}
    for path in _agent_files():
        agent = parse_agent_file(path)
        if agent.variant == "default":
            if agent.dimension in defaults:
                raise AgentDefError(
                    f"two default agents claim dimension {agent.dimension!r}: "
                    f"{defaults[agent.dimension].source.name} and {path.name}"
                )
            defaults[agent.dimension] = agent
        elif agent.variant == variant:
            overrides[agent.dimension] = agent

    out: dict[str, AgentDef] = {}
    for dim in DIMENSIONS:
        if dim not in wanted:
            continue
        if dim in overrides:
            out[dim] = overrides[dim]
            continue
        base = defaults.get(dim)
        if base is None:
            raise AgentDefError(
                f"no agent definition for dimension {dim!r} in {AGENTS_DIR}. Expected a file "
                f"with 'dimension: {dim}' in its frontmatter."
            )
        out[dim] = apply_variant(base, variant)
    return out


def validate(variant: str = "default") -> list[str]:
    """Check the whole control plane; return human-readable problems (empty means healthy).

    Used by ``--validate-agents`` and by the ablation runner's ``--dry-run`` so a sweep fails
    on a typo before it spends anything.
    """
    problems: list[str] = []
    try:
        agents = load_agents(variant=variant)
    except AgentDefError as exc:
        return [str(exc)]

    for stem in (*MANDATORY_HOOKS, WEB_BLOCK_HOOK):
        if not (HOOKS_DIR / f"{stem}.py").exists():
            problems.append(
                f"mandatory hook {stem}.py is missing from {HOOKS_DIR} — scoring agents would "
                "run without the contamination guard"
            )

    skills_dir = REPO_ROOT / ".claude" / "skills"
    for agent in agents.values():
        # Tool grant and tool policy have to agree. `hook_scripts` now derives the web guard
        # from `allow_web` so neither state below is reachable, which is the point: this is the
        # regression guard for the invariant, and it is what the validator was missing when it
        # passed an `allweb` arm whose five no-web agents held a web grant *and* the hook
        # denying every web call.
        attached = {p.stem for p in agent.hook_scripts}
        if agent.allow_web and WEB_BLOCK_HOOK in attached:
            problems.append(
                f"{agent.source.name} (variant={agent.variant}): holds a web grant "
                f"({sorted(agent.tools)}) and the {WEB_BLOCK_HOOK} hook, which denies every web "
                "call. The grant is dead and the arm measures the no-web condition."
            )
        if not agent.allow_web and WEB_BLOCK_HOOK not in attached:
            problems.append(
                f"{agent.source.name} (variant={agent.variant}): has no web grant but no "
                f"{WEB_BLOCK_HOOK} hook either, so nothing enforces the restriction beyond the "
                "allowlist."
            )
        if "unknown" not in agent.sections.raw and "unknown" not in agent.sections.omit:
            problems.append(
                f"{agent.source.name}: role 'unknown' is neither raw nor omitted, so "
                "unrecognized headings will be stubbed. Add 'unknown' to context.sections.raw "
                "— an unclassified section is body text and should be sent."
            )
        for skill in agent.skills:
            if not (skills_dir / skill / "SKILL.md").exists():
                problems.append(f"{agent.source.name}: skill {skill!r} has no "
                                f"{skills_dir / skill / 'SKILL.md'}")
        if agent.sections.omit and agent.variant == "default":
            problems.append(
                f"{agent.source.name}: a default agent uses context.sections.omit "
                f"({sorted(agent.sections.omit)}). Omitted sections are invisible to the agent, "
                "which is an ablation condition, not a default. Use a stub instead."
            )
    return problems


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


# ══ The dispatcher — render each agent's context, run them, audit what comes back ═══════════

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
    if tool_name in FS_TOOLS:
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
        desc=DIMENSION_DESCRIPTIONS[agent.dimension],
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
        cwd=str(REPO_ROOT),
        setting_sources=["project"],       # discovers .claude/skills/
        skills="all",
        mcp_servers={"score": server},
        allowed_tools=agent.allowed_tools,
        disallowed_tools=sorted(FS_TOOLS),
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
                    if not holder.get("rationale") or holder.get("score") is None:
                        # The agent may have been cut off by the turn or budget cap before it
                        # called submit_score, or submitted a score that would not parse.
                        # Try to recover a verdict from its final text.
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
    """Best-effort ``{rationale, score}`` from a free-text final message.

    Fills whatever is *missing or empty*, not merely absent. ``submit_score`` writes
    ``score=None`` when the model hands it an unparseable number and ``rationale=""`` when it
    hands it nothing, so the earlier ``setdefault`` saw both keys present and recovered
    nothing — exactly in the case a malformed submit needs it.
    """
    obj = _extract_json_obj(text)
    if not isinstance(obj, dict) or "score" not in obj:
        return
    if not holder.get("rationale"):
        holder["rationale"] = str(obj.get("rationale", "")).strip()
    if holder.get("score") is None:
        try:
            holder["score"] = max(1, min(10, int(obj["score"])))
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
def _audit(result: dict, ledger: dict) -> dict:
    """Resolve an agent's citations against the ledger.

    Literally the same audit the ``grounded`` backend applies — one shared implementation in
    :func:`ledger.audit_citations` — so ``grounded: false`` and ``defaulted: true`` mean the
    same thing in both artifacts.
    """
    return ledger_mod.audit_citations(
        ledger,
        cited_ids=result.get("cited_record_ids"),
        rationale=result.get("rationale"),
        score=result.get("score"),
        missing_rationale="(agent produced no rationale)",
    )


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
    agents = load_agents(dimensions, variant=variant)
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

    judgments = {dim: _audit(by_dim[dim], ledger) for dim in dims}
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
    agents = load_agents(dimensions, variant=variant)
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
