"""The manifest that makes "frozen" a property rather than a convention.

``bench/`` defines the test. If the thing being optimized can edit the test, the loop stops
improving the system and starts improving the score — quoting autoresearch's own ``program.md``,
freezing the evaluator "stops the agent from making the test easier instead of the model better."

Three independent enforcements, because each fails differently:

1. **This file** — a sha256 per path, asserted by ``tests/test_frozen.py``. Catches an edit that
   already happened, including one made outside Claude Code entirely.
2. **``.claude/hooks/block_frozen.py``** — denies the edit by tool policy. Catches it before it
   happens, but only for an agent going through the hook.
3. **``tests/test_boundaries.py``** — an AST scan proving ``bench/`` never imports ``system``.
   Catches the subtler failure, where nobody edited the test but the test learned to read the
   policy and the metric quietly became a function of the thing it measures.

Updating a hash is legitimate — the benchmark is not finished — but it must be **deliberate and
visible in a diff**: run ``python -m novelty_rag.bench.FROZEN --update`` and say in the commit
message what changed and why. What must never happen is a hash drifting silently while a loop is
running against it, because every ledger row written before the change then means something
different from every row after it.
"""
from __future__ import annotations

import sys
import re
from pathlib import Path

from novelty_rag.core.envelope import file_sha256

BENCH_DIR = Path(__file__).resolve().parent

#: Every file whose content defines the test. ``FROZEN.py`` itself is excluded — it cannot
#: contain its own hash — and so is ``__pycache__``.
FROZEN_FILES: tuple[str, ...] = (
    "__init__.py",
    "citations.py",
    "firewall.py",
    "goldset.py",
    "label.py",
    "metrics.py",
    "mine.py",
    "report.py",
    "resolve.py",
    "schemas.py",
    "temporal.py",
)

#: sha256 per path, relative to ``bench/``. Regenerate with ``--update``.
HASHES: dict[str, str] = {
    "__init__.py": "f5e0f7e414483a018acbd73430552f4fd2e24b8cc47994039f91c77bc747aefc",
    "citations.py": "41ee6933afe4ee28564ca248b602a2e3fb68022711bcff804fe3f4b3782c42ba",
    "firewall.py": "3bc20c7e8204103390b5b8386b4a53e89fe4cc3cf67435b4a180f4472c02ef18",
    "goldset.py": "c7aa545c78df5b531dba3bd00d8f8f5e4b9b36ad9c57c982908fe75a47aa104a",
    "label.py": "e417554f06efb7f2770f6b66396ba6121a8429213ef78b43b29fa23caf799162",
    "metrics.py": "b4801ad301f6dc7db1d274ddf294341eed6b19f4fcf1ed7defda5388c37dd729",
    "mine.py": "e2a8da866d2d113ac27f84c5df35bbc1429d14b6731f10588d4bd38456376f8d",
    "report.py": "8003875248ede56fcf7399083de3342ac9de01a6d93d554ed2ff82c9606aa653",
    "resolve.py": "bb99c7ca7fdc8fe7d428f33b5eea065b3c69d42dd1e65a2a657854075ef04cfc",
    "schemas.py": "f197e1d7d90493516b633e800b733ba74a0f798100fbcfbdef5d8ad056b080d3",
    "temporal.py": "5924d18895c30d4110466f7d2434039b38d49cdc5162cc2fcf4ee23fb016726d",
}


def current() -> dict[str, str]:
    """Hash every frozen file as it is on disk right now."""
    return {
        name: file_sha256(BENCH_DIR / name)
        for name in FROZEN_FILES
        if (BENCH_DIR / name).exists()
    }


def verify() -> list[str]:
    """Problems, most serious first. ``[]`` means the benchmark is intact.

    An empty :data:`HASHES` is *not* an error — it is the uninitialized state, reported by
    :func:`describe` so a run manifest records "unpinned" rather than silently claiming frozen.
    """
    if not HASHES:
        return []
    now = current()
    problems = [f"{name}: file is missing" for name in HASHES if name not in now]
    problems += [
        f"{name}: content changed (pinned {HASHES[name][:12]}, on disk {now[name][:12]})"
        for name in sorted(set(HASHES) & set(now))
        if HASHES[name] != now[name]
    ]
    problems += [
        f"{name}: new frozen file is not pinned — run --update" for name in sorted(now)
        if name not in HASHES
    ]
    return problems


def describe() -> dict:
    """What every run manifest records about the benchmark's integrity."""
    problems = verify()
    return {
        "pinned": bool(HASHES),
        "n_files": len(FROZEN_FILES),
        "intact": bool(HASHES) and not problems,
        "problems": problems,
    }


def _render(hashes: dict[str, str]) -> str:
    body = "\n".join(f'    "{name}": "{digest}",' for name, digest in sorted(hashes.items()))
    return "HASHES: dict[str, str] = {\n" + body + "\n}\n"


#: Matches the assignment in both its states — the empty ``{}`` one-liner and a populated
#: multi-line block — so the first ``--update`` after adding this file works like every later one.
_ASSIGNMENT_RE = re.compile(r"^HASHES: dict\[str, str\] = \{.*?^\}\n|^HASHES: dict\[str, str\] = \{\}\n",
                            re.DOTALL | re.MULTILINE)


def update() -> int:
    """Rewrite :data:`HASHES` in place from the files on disk."""
    path = Path(__file__)
    text = path.read_text(encoding="utf-8")
    rendered = _render(current())
    new_text, n = _ASSIGNMENT_RE.subn(lambda _: rendered, text, count=1)
    if n != 1:
        raise RuntimeError(f"could not locate the HASHES assignment in {path}")
    path.write_text(new_text, encoding="utf-8")
    print(f"pinned {len(current())} files in {path.name}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--update" in argv:
        return update()
    problems = verify()
    if not HASHES:
        print("FROZEN: unpinned — run `python -m novelty_rag.bench.FROZEN --update`")
        return 0
    for problem in problems:
        print(f"FROZEN: {problem}", file=sys.stderr)
    print(f"FROZEN: {'intact' if not problems else 'CHANGED'} "
          f"({len(HASHES)} files pinned)")
    return 1 if problems else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
