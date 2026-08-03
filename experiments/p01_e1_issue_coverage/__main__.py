"""Umbrella entry point: ``python -m experiments.p01_e1_issue_coverage <command> [args]``.

Identical semantics to invoking the submodule directly
(``python -m experiments.p01_e1_issue_coverage.coverage ...``); this form just saves typing and makes
the pipeline order discoverable.
"""
from __future__ import annotations

import sys

COMMANDS = {
    "issues": "experiments.p01_e1_issue_coverage.issues",
    "coverage": "experiments.p01_e1_issue_coverage.coverage",
    "render": "experiments.p01_e1_issue_coverage.render",
    "metrics": "experiments.p01_e1_issue_coverage.metrics",
    "consensus": "experiments.p01_e1_issue_coverage.consensus",
}

USAGE = """\
usage: python -m experiments.p01_e1_issue_coverage <command> [args]

commands (run in this order):
  issues     extract the canonical human issue list, once per paper
  coverage   judge one arm's reviews against those issues
  render     write the side-by-side markdown  (no API calls)
  metrics    compute coverage statistics       (no API calls)
  consensus  rank every concern by how many sources raised it, humans flagged
             (1 cached clustering call per paper)

`python -m experiments.p01_e1_issue_coverage <command> --help` for each command's options.
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"unknown command {command!r}\n\n{USAGE}", file=sys.stderr)
        return 2
    import importlib
    return importlib.import_module(COMMANDS[command]).main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
