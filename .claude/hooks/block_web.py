#!/usr/bin/env python3
"""PreToolUse hook — deny every web call.

Attached to any dimension agent whose `.claude/scoring-agents/score-*.md` grants no web tools.
The dispatcher already omits WebSearch/WebFetch from those agents' `allowed_tools`, so this
is defence in depth: the tool allowlist is advice the model can try to route around (via a
skill, an MCP server, a renamed tool), while a PreToolUse deny is enforcement.

Why deny rather than trim: for the five internal dimensions the paper text IS the evidence,
and a web page is both a cost multiplier (the SDK re-bills accumulated context every turn)
and a contamination vector (search results for a paper's title surface its reviews).

Protocol: reads the PreToolUse event JSON on stdin, prints a deny decision on stdout for web
tools, stays silent for everything else. Same contract as Claude Code's command hooks, so
this file also works verbatim in `.claude/settings.json`.
"""
import json
import sys

_WEB_TOOLS = ("WebSearch", "WebFetch")


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # fail-open on unparseable input rather than wedge the agent

    if event.get("tool_name", "") in _WEB_TOOLS:
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "This dimension is scored from the paper text and the supplied evidence "
                    "only; web access is disabled for it. Judge on what you were given and "
                    "say in your rationale if the evidence is insufficient."
                ),
            }
        }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
