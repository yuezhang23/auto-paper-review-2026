#!/usr/bin/env python3
"""PreToolUse hook — deny writes to the frozen half of `novelty_rag/`.

`novelty_rag/bench/` defines the test: how a reviewer's novelty argument becomes a gold record,
which papers are admissible, what the metrics are, and the seed the bootstrap runs on. The
optimization loop in `novelty_rag/loop/` edits `novelty_rag/system/policy.yaml` and hill-climbs
`recall_absent_at_20` against that test.

If the thing being optimized can edit the test, the loop stops improving the system and starts
improving the score. Quoting karpathy/autoresearch's own `program.md`, freezing the evaluator
"stops the agent from making the test easier instead of the model better."

Also guards `goldset/` — the answer key itself — and `.claude/hooks/`, so a loop iteration cannot
disable its own guard.

This is enforcement, not the only enforcement. `novelty_rag/bench/FROZEN.py` pins a sha256 per
path and a test asserts they match, which catches an edit made outside any hook. Updating a
frozen file is legitimate; it just has to be done deliberately by a human, with `--update` and a
commit message, rather than by an agent mid-loop.

Protocol: reads the PreToolUse event JSON on stdin, prints a deny decision on stdout for a write
targeting a frozen path, stays silent otherwise. Also usable as a `.claude/settings.json`
command hook, and testable standalone:

    echo '{"tool_name":"Edit","tool_input":{"file_path":"novelty_rag/bench/metrics.py"}}' \
        | python .claude/hooks/block_frozen.py
"""
import json
import re
import sys

#: Tools that can change a file on disk. `Read`/`Grep` are deliberately absent: reading the
#: benchmark is fine and often necessary — the loop's proposer needs to know what it is being
#: scored on. Only mutation is denied.
_WRITE_TOOLS = frozenset({"Write", "Edit", "MultiEdit", "NotebookEdit"})

#: Path fragments that are frozen. Matched against the POSIX-normalized path, so an absolute
#: path, a relative one, and a `../` walk all resolve to the same check.
_FROZEN_PREFIXES = (
    "novelty_rag/bench/",
    "novelty_rag/goldset/",
    ".claude/hooks/",
)

#: `Bash` is the obvious way around a file-tool deny, so the command string is scanned too. This
#: is a speed bump rather than a sandbox — a determined process can always write a file — but it
#: catches the realistic case: an agent reaching for `sed -i` or `>` because Edit was refused.
_BASH_WRITE = re.compile(
    r"(?:>>?|\btee\b|\bsed\b\s+-i|\bcp\b|\bmv\b|\brm\b|\btruncate\b|\bdd\b)"
)


def _normalize(path: str) -> str:
    return str(path or "").replace("\\", "/")


def _is_frozen(path: str) -> str:
    norm = _normalize(path)
    for prefix in _FROZEN_PREFIXES:
        if prefix in norm:
            return prefix
    return ""


def _deny(reason: str) -> None:
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }))


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # fail-open on unparseable input rather than wedge the caller

    tool_name = event.get("tool_name", "")
    tool_input = event.get("tool_input") or {}

    if tool_name in _WRITE_TOOLS:
        if prefix := _is_frozen(tool_input.get("file_path", "")):
            _deny(
                f"{prefix} is the frozen half of the novelty benchmark and cannot be edited "
                "from inside the optimization loop. The loop's only tunable surface is "
                "novelty_rag/system/policy.yaml (plus new channel modules under "
                "system/channels/). If the benchmark itself is genuinely wrong, stop the loop "
                "and change it deliberately: edit the file by hand, run "
                "`python -m novelty_rag.bench.FROZEN --update`, and record why in the commit."
            )
        return 0

    if tool_name == "Bash":
        command = str(tool_input.get("command", ""))
        if _BASH_WRITE.search(command) and (prefix := _is_frozen(command)):
            _deny(
                f"This command appears to write under {prefix}, which is frozen. Reading it is "
                "fine; changing it from inside the loop is not. See "
                "novelty_rag/bench/FROZEN.py."
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
