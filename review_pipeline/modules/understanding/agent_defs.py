"""Load the dimension-scoring agents from ``.claude/scoring-agents/``.

Stage 9b's ``agents`` backend keeps its control plane in markdown, not in Python: one
``.claude/scoring-agents/score-<dimension>.md`` per quality dimension, whose frontmatter
declares the model, tool grant, hooks, skills and — the part that matters for ablations — **which sections of
the paper that dimension's agent is shown**. The body is the agent's system prompt. This module
turns those files into :class:`AgentDef` records and nothing else; the dispatcher in
``agent_scorer`` decides what to do with them.

Why the control plane lives outside the code: the per-dimension context recipe is the variable
an ablation study varies. When it is a dict literal in a Python module, changing it is a code
change, a diff, and a question about whether the old numbers are still comparable. As a file
with a name, an arm is a filename and a run is reproducible from the tree.

Two loading rules that exist because of how the ablations are run:

**A file beats a transform.** ``--agent-variant fullraw`` applies the mechanical transform from
``variants.yaml`` to all 7 agents, but a hand-written ``score-originality.fullraw.md`` overrides
it for that one dimension. Prose ablations and shape ablations compose without fighting.

**Unlisted section roles become visible stubs, never silent drops.** The role vocabulary can grow
(``rubric._ROLE_PATTERNS``) and papers invent headings nobody anticipated; the safe failure is
"we showed it anyway, marked as a stub". Only an explicit ``omit`` drops a section, and only the
``silent``/``ledgeronly`` variants use that — deliberately, to measure what it costs.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

from review_pipeline.infra.tools import DIMENSIONS
from review_pipeline.modules.understanding.rubric import SectionRole

logger = logging.getLogger(__name__)

#: Repo root — ``modules/understanding/agent_defs.py`` → four parents up. The control plane is
#: at ``<repo>/.claude/``, alongside the skills the Agent SDK discovers via
#: ``setting_sources=["project"]``.
REPO_ROOT = Path(__file__).resolve().parents[3]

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
                logger.warning("[agent_defs] %s declares hook %r but %s does not exist",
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
    raise AgentDefError(f"{source.name}: {field_name} must be a list or string, got {type(value).__name__}")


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
