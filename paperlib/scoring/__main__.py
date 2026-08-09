"""Free introspection over the scoring control plane — no API call, no cost.

    python -m paperlib.scoring --list-dimensions
    python -m paperlib.scoring --validate-agents [--variant NAME]

``--validate-agents`` is the one to run after editing anything under
``.claude/scoring-agents/`` or ``.claude/skills/``: it catches schema errors, missing skills,
missing hooks and any grant/guard mismatch, and it costs nothing. The alternative is finding
out from a paid run that an agent was silently misconfigured.

This lived on the pipeline CLI before that pipeline was removed. It is a property of the
control plane rather than of any one caller, so it belongs beside the code that reads it.
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m paperlib.scoring", description=__doc__)
    parser.add_argument("--list-dimensions", action="store_true",
                        help="the 7 dimensions and the agent variants that exist")
    parser.add_argument("--validate-agents", action="store_true",
                        help="check every agent file against the schema, its skills and hooks")
    parser.add_argument("--variant", default="default",
                        help="which agent variant to validate (default: default)")
    args = parser.parse_args(argv)

    if not (args.list_dimensions or args.validate_agents):
        parser.print_help()
        return 0

    from paperlib.scoring import agent_scorer
    from paperlib.tools import DIMENSIONS

    if args.list_dimensions:
        print("Quality dimensions:")
        for dim in DIMENSIONS:
            print(f"  {dim}")
        print("\nAgent variants:")
        for name in agent_scorer.available_variants():
            print(f"  {name}")

    if args.validate_agents:
        problems = agent_scorer.validate(variant=args.variant)
        if problems:
            print(f"{len(problems)} problem(s) in {agent_scorer.SCORING_AGENTS_DIR}:",
                  file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
        agents = agent_scorer.load_agents(variant=args.variant)
        print(f"{len(agents)} agent(s) valid (variant={args.variant}):")
        for dim, agent in agents.items():
            print(f"  {dim:44} {agent.source.name:52} "
                  f"web={'yes' if agent.allow_web else 'no ':3} "
                  f"raw_roles={len(agent.sections.raw)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
