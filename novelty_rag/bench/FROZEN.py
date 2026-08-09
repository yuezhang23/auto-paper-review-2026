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
    "__init__.py": "6cb975a9cf6f25d7df1b252d1802eee3c683ba420024c5f08e5f43bed034eafb",
    "citations.py": "a9cc4ae2d0b7d9e5174b005c13996f4d751bb9ef001340855f2b818640f55183",
    "firewall.py": "d619bfe4696903ffc95b331657d3c59d80c74e44f776d2b4a475352877587a8f",
    "goldset.py": "6ce5ae1cd4c5caf00dadb2520709b55fc1b49164086164d6c1609ee20d6b4000",
    "label.py": "e417554f06efb7f2770f6b66396ba6121a8429213ef78b43b29fa23caf799162",
    "metrics.py": "8efd6d4dd8799089b4de4410a25371a0126523b1853881621b70c32f6033e30c",
    "mine.py": "bf0b29f6a844d3aee48a338337633f96ad297e3852c3fb2671120ece0876b4c4",
    "report.py": "8003875248ede56fcf7399083de3342ac9de01a6d93d554ed2ff82c9606aa653",
    "resolve.py": "f6a1072f3cf4029704eb6782245bf6bfc9dfda8be27e9f0b0881dfc2848dc8f2",
    "schemas.py": "9e4f062ad4fbaad5edf20ff8d4b1fe34aaaaca49bd108721899e9ac43cdbf89c",
    "temporal.py": "370417597b29d979c35078f1ba5de70def47fe807e299c6d5bd84d7fe87106bb",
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
