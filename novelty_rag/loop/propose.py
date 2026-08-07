"""What to try next — and, once the knobs stop paying, what new idea to inject.

Two proposers, deliberately, because they answer different questions and cost different amounts.

**``sweep`` (default)** walks a fixed, ordered list of single-knob edits. It is deterministic,
costs nothing, and is what the smoke test runs: a loop whose proposer is itself a language model
cannot be debugged, because a failed iteration might be a bad policy or a bad proposal and
nothing distinguishes them. Get the machinery right on a proposer that always does the same
thing, then swap it.

**``agent``** asks a model. It is shown the incumbent policy, the ledger, per-channel
contribution, and the queries the system actually issued — and **never a gold title**. Not
because the loop is forbidden to read the oracle (it is the human's tool and reads it freely) but
because anything the proposer sees can reach a prompt through a policy it writes, and the one
rule that must not bend is that the answer key never reaches the system. The contamination
firewall is the backstop and it fires on prompts, so a leak quarantines the paper rather than
scoring it.

**Stagnation escalates the kind of change.** After ``STAGNATION_PATIENCE`` consecutive
measured-and-rejected iterations, more knob-turning is not the answer, and
:func:`propose_channel` instead writes a new channel module — one file, one function,
``queries(ctx, n_queries) -> list[str]`` — into ``system/channels/``. That is the only path by
which new code enters the system.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from novelty_rag.core.llm import CallLedger, call_tool_json
from novelty_rag.system import CHANNELS_DIR
from novelty_rag.system import policy as policy_mod


@dataclass(frozen=True)
class Proposal:
    """One thing to try. ``changes`` is a dotted-path diff so it prints on one line."""

    changes: dict[str, Any]
    rationale: str = ""
    kind: str = "knob"          # "knob" | "channel"
    channel_name: str = ""
    channel_source: str = ""

    @property
    def label(self) -> str:
        if self.kind == "channel":
            return f"+channel:{self.channel_name}"
        return ", ".join(f"{k}={v}" for k, v in sorted(self.changes.items())) or "(no-op)"


#: The sweep, in the order it is tried. Ordered by expected value per call spent: turning a free
#: channel on before an expensive one, and retuning fusion (which costs *nothing* to re-measure,
#: since neither sub-hash moves) before anything that re-issues queries.
SWEEP: tuple[dict[str, Any], ...] = (
    {"channels.method_terms.enabled": True},        # free channel, no new LLM calls
    {"fusion.k": 30},                               # free to re-measure: re-fuses cached output
    {"fusion.k": 10},
    {"channels.per_claim.weight": 2.5},             # free to re-measure
    {"channels.title.weight": 0.5},                 # free to re-measure
    {"channels.abstract.n_queries": 5},             # re-issues one channel's queries
    {"channels.per_claim.n_queries": 4},
    {"channels.hyde.enabled": True},                # the expensive one, tried last
    {"expansion.citation_hops": 1},
    {"final_cap": 60},
)


def sweep(policy, tried: set[str], *, order: Sequence[dict[str, Any]] = SWEEP) -> Proposal | None:
    """The next untried single-knob edit, or ``None`` when the sweep is exhausted.

    Skips an edit that lands on an already-measured policy — including one reached by a different
    route, since the check is on the resulting hash rather than on the diff.
    """
    for changes in order:
        candidate = policy_mod.mutate(policy, changes)
        if candidate.policy_hash in tried or policy_mod.validate(candidate):
            continue
        return Proposal(changes=changes, rationale="sweep", kind="knob")
    return None


# ── the agent proposer ────────────────────────────────────────────────────────────

PROPOSE_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_policy_change",
        "description": "One change to try next, as dotted paths into policy.yaml.",
        "parameters": {
            "type": "object",
            "properties": {
                "changes": {
                    "type": "object",
                    "description": (
                        "Dotted-path edits, e.g. {\"fusion.k\": 30, "
                        "\"channels.hyde.enabled\": true}. Change ONE thing unless two are "
                        "genuinely inseparable — a two-knob change that helps tells you nothing "
                        "about which knob did it."
                    ),
                    "additionalProperties": True,
                },
                "rationale": {
                    "type": "string",
                    "description": "One sentence: what you expect this to fix, and why.",
                },
            },
            "required": ["changes", "rationale"],
        },
    },
}

PROPOSE_SYSTEM = """\
You are tuning a retrieval system that looks for prior work which may have anticipated a paper's
contribution. You change one thing at a time and you are scored on `recall_absent_at_20` — the
fraction of genuinely-uncited prior works the system surfaces in its top 20.

You will be shown the current policy, every configuration already measured, and which retrieval
channel found the hits that were found. You are NOT shown which specific works were missed. Work
from the aggregates.

Rules:
- Propose a change that has not already been measured. Repeating a measured configuration wastes
  an iteration and tells you nothing new.
- Prefer changes that cost nothing to measure. Fusion weights and `fusion.k` re-rank already-
  retrieved candidates, so they re-measure for free; enabling a channel or raising a query count
  issues new API calls.
- A channel contributing zero hits over several iterations is a candidate for disabling, not for
  more queries.
- `final_cap` is clamped to [40, 60] and cannot move `recall@20` — do not propose it as a fix.
- The bootstrap seed, the k values and the metric are not yours to change and are not in the
  policy."""

CHANNEL_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_channel_module",
        "description": "A new retrieval channel, as one Python module.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string",
                         "description": "lower_snake_case module name, e.g. `problem_framing`"},
                "rationale": {"type": "string",
                              "description": "What kind of prior work the existing channels "
                                             "structurally cannot reach, and why this reaches it."},
                "source": {
                    "type": "string",
                    "description": (
                        "The complete module. It must define exactly one public function:\n"
                        "    def queries(ctx, n_queries: int) -> list[str]\n"
                        "`ctx` exposes: ctx.paper (.title, .abstract(), .body_text(), "
                        ".markdown()), ctx.claims (list of dicts with 'claim', 'core_mechanism', "
                        "'setting'), and ctx.ask(tool, system, user, stage=...) for a structured "
                        "model call. Return search query strings. Do not import anything outside "
                        "the standard library, and do not read files."
                    ),
                },
            },
            "required": ["name", "rationale", "source"],
        },
    },
}

CHANNEL_SYSTEM = """\
Tuning the existing knobs has stopped producing measurable improvement, so the system needs a
retrieval channel it does not currently have.

The existing channels search on: the paper's title; model-written queries from its abstract; one
set of model-written queries per extracted novelty claim; optionally a hypothetical scooping
abstract (HyDE); optionally distinctive technical phrases lifted from the method section.

What they share, and what you should try to break: they all start from how *this* paper describes
itself. Prior work that solved the same problem in a different subfield, under different
terminology, or as a special case of something more general, is reachable by none of them.

Write one module. One function. Keep it short enough to read."""

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,31}$")

#: A hatch-written module may not import these. It runs in-process, so an unrestricted import is
#: an unrestricted program — and `novelty_rag.bench` in particular would let it read the answer.
_FORBIDDEN_IMPORTS = ("novelty_rag.bench", "goldset", "metadata_300", "subprocess", "os.system")


def _channel_problems(name: str, source: str) -> list[str]:
    problems: list[str] = []
    if not _NAME_RE.match(name or ""):
        problems.append(f"channel name {name!r} is not lower_snake_case of length 3-32")
    if name in policy_mod.BUILTIN_CHANNELS:
        problems.append(f"{name!r} would shadow a builtin channel")
    if "def queries(" not in (source or ""):
        problems.append("module does not define `queries(ctx, n_queries)`")
    for forbidden in _FORBIDDEN_IMPORTS:
        if forbidden in (source or ""):
            problems.append(f"module references {forbidden!r}, which a channel may not touch")
    try:
        compile(source or "", f"<channel {name}>", "exec")
    except SyntaxError as exc:
        problems.append(f"module does not parse: {exc}")
    return problems


def observation(policy, ledger_rows: Sequence[dict], summary: dict | None,
                queries: dict[str, list[str]] | None = None) -> str:
    """What the proposer is shown. Aggregates and queries; never a gold title.

    The narrowness is the safeguard. Anything in here can reach a prompt through a policy the
    proposer writes, so the observation channel is kept to things that are already the system's
    own output.
    """
    from novelty_rag.core import mdfmt as md
    from novelty_rag.loop import ledger as ledger_mod

    parts = [
        "CURRENT POLICY",
        json.dumps(policy.to_dict(), indent=2),
        "",
        "ITERATIONS SO FAR (higher `value` is better; a change is kept only when the paired "
        "interval excludes zero)",
        ledger_mod.render(ledger_rows) if ledger_rows else "(none yet)",
    ]
    if summary:
        contribution = summary.get("channel_contribution") or {}
        parts += [
            "",
            "WHICH CHANNEL FOUND THE HITS",
            md.md_table(["channel", "gold hits"], [[k, v] for k, v in contribution.items()])
            if contribution else "(no hits yet — every channel is contributing nothing)",
            "",
            f"edge_precision  {md.fmt_estimate(summary.get('edge_precision', {}))}",
            f"argument_recall {md.fmt_estimate(summary.get('argument_recall', {}))}",
        ]
    if queries:
        sample = {k: v[:3] for k, v in sorted(queries.items())}
        parts += ["", "QUERIES THE SYSTEM ACTUALLY ISSUED (one paper, for flavour)",
                  json.dumps(sample, indent=2)]
    return "\n".join(parts)


def propose_knob(policy, ledger_rows: Sequence[dict], summary: dict | None, vendor, *,
                 tried: set[str], queries=None, call_ledger: CallLedger | None = None,
                 retries: int = 3) -> Proposal | None:
    """Ask a model for the next edit. Falls back to the sweep when it will not cooperate.

    Falling back rather than failing is deliberate: an iteration that produces no proposal is a
    wasted hour of wall clock, and the sweep is a perfectly good answer to "what next".
    """
    user = observation(policy, ledger_rows, summary, queries)
    for _ in range(max(1, retries)):
        raw = call_tool_json(vendor, PROPOSE_TOOL, PROPOSE_SYSTEM, user,
                             stage="propose", max_tokens=1200, label="propose",
                             ledger=call_ledger)
        changes = raw.get("changes") or {}
        if not isinstance(changes, dict) or not changes:
            continue
        candidate = policy_mod.mutate(policy, changes)
        if policy_mod.validate(candidate) or candidate.policy_hash in tried:
            # Tell it what went wrong and let it try again; a proposer that cannot see its own
            # invalid proposal will make the same one forever.
            user += (f"\n\nREJECTED: {changes} — "
                     f"{'already measured' if candidate.policy_hash in tried else '; '.join(policy_mod.validate(candidate))}")
            continue
        return Proposal(changes=changes, rationale=str(raw.get("rationale") or ""), kind="knob")
    return sweep(policy, tried)


def propose_channel(policy, ledger_rows: Sequence[dict], summary: dict | None, vendor, *,
                    queries=None, call_ledger: CallLedger | None = None,
                    retries: int = 2) -> Proposal | None:
    """The stagnation hatch: write a new retrieval channel. Validated before it lands."""
    user = observation(policy, ledger_rows, summary, queries)
    for _ in range(max(1, retries)):
        raw = call_tool_json(vendor, CHANNEL_TOOL, CHANNEL_SYSTEM, user,
                             stage="propose", max_tokens=3000, label="propose-channel",
                             ledger=call_ledger)
        name = str(raw.get("name") or "").strip()
        source = str(raw.get("source") or "")
        if problems := _channel_problems(name, source):
            user += f"\n\nREJECTED: {'; '.join(problems)}"
            continue
        return Proposal(
            changes={f"channels.{name}.enabled": True,
                     f"channels.{name}.weight": 1.0,
                     f"channels.{name}.n_queries": 3},
            rationale=str(raw.get("rationale") or ""),
            kind="channel", channel_name=name, channel_source=source,
        )
    return None


def land_channel(proposal: Proposal) -> None:
    """Write a hatch-proposed channel to disk so ``policy.validate`` will accept it.

    Written *before* the policy that enables it, because ``available_channels()`` reads the
    directory — a policy naming a module that does not exist yet is invalid, and would be
    rejected as a malformed proposal rather than run.
    """
    if proposal.kind != "channel":
        return
    CHANNELS_DIR.mkdir(parents=True, exist_ok=True)
    init = CHANNELS_DIR / "__init__.py"
    if not init.exists():
        init.write_text(
            '"""Retrieval channels added by the loop\'s stagnation hatch.\n\n'
            'Each module defines exactly one public function::\n\n'
            '    def queries(ctx, n_queries: int) -> list[str]\n\n'
            'Landed here by ``loop/propose.py`` after validation, and enabled by the policy that\n'
            'was proposed alongside it. Written by an agent; read them before trusting them.\n'
            '"""\n',
            encoding="utf-8",
        )
    header = (
        f'"""{proposal.channel_name} — a retrieval channel proposed by the stagnation hatch.\n\n'
        f"Rationale given at proposal time:\n{proposal.rationale}\n"
        f'"""\n'
    )
    (CHANNELS_DIR / f"{proposal.channel_name}.py").write_text(
        header + proposal.channel_source.lstrip("\n"), encoding="utf-8"
    )
