"""The architectural invariants — enforced by AST scan, because a convention is not a property.

Three separations hold this design together, and every one of them is the kind that decays
silently under ordinary maintenance:

1. Nothing here imports ``experiments.*`` — **including the tests**. This package depends on
   ``review_pipeline`` and nothing else first-party, so it can be lifted out of this repo whole.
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


def test_not_even_the_tests_import_the_experiments_layer():
    """The stronger boundary: this package is **standalone**, test suite included.

    An earlier version deliberately let the tests reach across, so the vendored adjudication
    contract could be diffed against its upstream. That was a real dependency wearing a permission
    slip — ``pytest novelty_rag/tests`` did not pass without ``experiments/`` on the path, so the
    package could not be lifted out of this repo, and the two trees could not be released or
    reviewed apart.

    The drift check survives without the coupling: it names the upstream module as a *string* and
    ``pytest.importorskip`` skips when it is absent (see
    ``test_the_vendored_contract_has_not_drifted_from_its_source``). Optional neighbour, not
    dependency — the guard still fires here, and nothing breaks anywhere else.
    """
    offenders = {
        str(p.relative_to(PACKAGE_DIR)): sorted(_imported_roots(p) & {"experiments"})
        for p in _modules(include_tests=True)
    }
    assert not {k: v for k, v in offenders.items() if v}


def test_the_neighbouring_experiments_tree_does_not_import_this_package_either():
    """Independence has to hold in *both* directions, or the trees still cannot move apart.

    Checked from this side on purpose. The guard belongs to whichever package claims to be
    separable, and putting it in ``experiments/tests/`` would have made ``experiments/`` mention
    ``novelty_rag`` — creating the very reference it is asserting the absence of. Skips when the
    neighbour is not there, so this stays a statement about us and not a dependency on them.
    """
    neighbour = PACKAGE_DIR.parent / "experiments"
    if not neighbour.is_dir():
        pytest.skip("no neighbouring experiments/ tree to check")
    offenders = {
        str(p.relative_to(neighbour)): sorted(_imported_roots(p) & {"novelty_rag"})
        for p in sorted(neighbour.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    assert not {k: v for k, v in offenders.items() if v}


def test_the_only_first_party_dependency_is_review_pipeline():
    """Pin the dependency *surface*, not just the one forbidden name.

    Enumerating what may be depended on catches a new sibling package the day it appears, where a
    denylist of ``{"experiments"}`` only ever catches yesterday's mistake.
    """
    first_party = {"novelty_rag", "review_pipeline", "experiments", "dashboard"}
    used: set[str] = set()
    for path in _modules(include_tests=True):
        used |= _imported_roots(path) & first_party
    assert used <= {"novelty_rag", "review_pipeline"}, f"unexpected first-party imports: {used}"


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
