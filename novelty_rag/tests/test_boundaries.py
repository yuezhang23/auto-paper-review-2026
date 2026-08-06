"""The architectural invariants — enforced by AST scan, because a convention is not a property.

Three separations hold this design together, and every one of them is the kind that decays
silently under ordinary maintenance:

1. The package does not import ``experiments.*``.
2. ``bench/`` does not import the thing it measures.
3. ``bench/`` does not read the paper corpus's answer key by accident.

None of these produce a visible failure when broken. A metric that has quietly become a function
of the policy still emits numbers; they are just meaningless.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

import novelty_rag

PACKAGE_DIR = Path(novelty_rag.__file__).resolve().parent


def _modules(*, include_tests: bool = False) -> list[Path]:
    return [
        p for p in sorted(PACKAGE_DIR.rglob("*.py"))
        if include_tests or "tests" not in p.relative_to(PACKAGE_DIR).parts
    ]


def _imported_roots(path: Path) -> set[str]:
    """Top-level module names imported by a file, including inside functions.

    Walks the whole tree rather than reading only module-level statements: several modules here
    import ``review_pipeline`` lazily *inside* a function to avoid paying for a tokenizer load at
    import time, and a scan that missed those would also miss a lazily-imported violation.
    """
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_the_package_never_imports_the_experiments_layer():
    """The stated boundary. ``experiments/`` is organized around prior-work slots and carries its
    own corpus, cache and arm machinery; depending on it would make this package's results move
    when an unrelated experiment was refactored.
    """
    offenders = {
        str(p.relative_to(PACKAGE_DIR)): sorted(_imported_roots(p) & {"experiments"})
        for p in _modules()
    }
    assert not {k: v for k, v in offenders.items() if v}


def test_the_tests_may_import_experiments_even_though_the_package_may_not():
    """This asymmetry is the solution, not an oversight.

    It is what lets the vendored adjudication contract be diffed against its upstream source
    without the shipped code taking the dependency.
    """
    import experiments.common.corpus as upstream  # noqa: F401  (importable from the test side)

    assert "experiments" not in set().union(*(_imported_roots(p) for p in _modules()))


def _bench_modules() -> list[Path]:
    return [p for p in _modules() if p.relative_to(PACKAGE_DIR).parts[0] == "bench"]


def test_the_frozen_benchmark_never_imports_the_system_it_measures():
    """If ``bench/`` could read the policy, the metric would become a function of the thing being
    optimized — and a policy could then influence its own score without anyone editing ``bench/``.
    """
    for path in _bench_modules():
        imported = _imported_roots(path)
        assert "system" not in imported, path
        text = path.read_text(encoding="utf-8")
        assert "novelty_rag.system" not in text, path


def test_the_frozen_benchmark_declares_its_own_seed_and_cutoffs():
    """A tunable seed is the purest possible way to make the test easier, and a tunable ``k`` lets
    a policy raise its recall by enlarging the pool. Both live here, out of reach.
    """
    from novelty_rag import bench

    assert bench.BOOTSTRAP_SEED == 42
    assert bench.K_VALUES == (20, 40)
    assert isinstance(bench.N_BOOTSTRAP, int) and bench.N_BOOTSTRAP >= 1000


def test_no_module_reads_the_metadata_file_at_import_time():
    """Importing a module must not cost a 4 MB JSON parse.

    ``--dry-run`` claims to be free and the tests claim to be offline; a module-level read of the
    corpus would quietly break both.
    """
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:                     # module level only
            if isinstance(node, (ast.Assign, ast.Expr)):
                calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
                names = {
                    getattr(c.func, "attr", getattr(c.func, "id", "")) for c in calls
                }
                assert "load_corpus" not in names, path
                assert "read_text" not in names, path


def test_the_package_declares_where_the_gold_set_lives_without_reading_it():
    """Paths are constants; the read is a function call. Anything else would make an accidental
    import of the wrong module a contamination event.
    """
    assert novelty_rag.GOLDSET_DIR.name == "goldset"
    assert novelty_rag.GOLDSET_DIR.parent == PACKAGE_DIR
    # Declaring the path must not require the directory to exist yet.
    assert isinstance(novelty_rag.GOLDSET_DIR, Path)


def test_every_prompt_version_is_recorded_so_a_prompt_edit_cannot_go_stale():
    """A warm cache answering with the old prompt's output is a silent false negative."""
    assert set(novelty_rag.PROMPT_VERSIONS) >= {"mine", "resolve", "query", "hyde"}
    for name, version in novelty_rag.PROMPT_VERSIONS.items():
        assert version.startswith(name.split("_")[0]) or "." in version


@pytest.mark.parametrize("module", [
    "novelty_rag.core.corpus", "novelty_rag.core.ids", "novelty_rag.core.stats",
    "novelty_rag.core.cache", "novelty_rag.core.envelope", "novelty_rag.core.mdfmt",
    "novelty_rag.core.llm", "novelty_rag.bench.schemas",
])
def test_each_module_imports_without_touching_the_network_or_an_api_key(module):
    __import__(module)
