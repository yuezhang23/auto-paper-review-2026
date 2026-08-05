#!/usr/bin/env python3
"""PreToolUse hook — deny filesystem and shell tools to scoring agents.

This is the answer-key guard. The ground-truth human reviews for every paper in the corpus
sit in `review_pipeline/data/metadata_300.json`, and the agents run with `cwd` set to the
repo so they can discover their skills. A scoring agent that can read the repo can read the
scores it is supposed to be predicting — and a contaminated score is worse than no score,
because nothing downstream can detect it.

Attached to every dimension agent unconditionally; agent definitions cannot opt out. The
dispatcher also sets these in `disallowed_tools`, which is the same reasoning as
`block_web`: an allowlist is configuration, a PreToolUse deny is enforcement.

Protocol: reads the PreToolUse event JSON on stdin, prints a deny decision on stdout for
filesystem/shell tools, stays silent otherwise. Also usable as a `.claude/settings.json`
command hook.
"""
import json
import sys

#: Anything that can read a file or run a process. `WebFetch` is deliberately absent — it is
#: governed by `block_web` / the per-agent tool grant, since some dimensions legitimately
#: need prior-art lookups.
_FS_TOOLS = frozenset({
    "Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "NotebookRead",
    "Bash", "BashOutput", "KillShell", "Grep", "Glob", "ListDir",
})


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # fail-open on unparseable input rather than wedge the agent

    tool_name = event.get("tool_name", "")
    if tool_name in _FS_TOOLS:
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    f"{tool_name} is disabled for scoring agents. The paper and its evidence "
                    "are already in your context; there is nothing on disk you are permitted "
                    "to read. Score from what you were given."
                ),
            }
        }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
