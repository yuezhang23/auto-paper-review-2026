"""The input bundle for the DeepReviewer notebook, and the contract on what comes back.

    python -m experiments.p01_e2_novelty_gate.bundle --out novelty_bundle.json

This package reimplements DeepReviewer 2.0's novelty gate on a general-purpose API model.
The notebook runs **the authors' actual weights** through the same gate, which answers a
question the reimplementation cannot ask of itself: is the contract in ``REFERENCE.md`` what
makes the verdicts, or is it the judge?

**The pool is shipped, not rebuilt.** Everything free and everything needing the repo — Module
2's section split, the References parse, arXiv metadata, the publication-date cutoff, baseline
promotion — happens here, and the candidate pool that comes out is the *same file* the API
judge was given (``results/p01_e2_novelty_gate/pool/<stem>.json``). Holding the evidence fixed
and varying only the judge is the whole point; a notebook that rebuilt its own pool would
confound the two. It also means Colab needs no corpus directory and no network beyond the
model download: one upload, and every prompt is already inside it.

**Baselines are ordered by the API judge's setting extraction.** Pool order depends on
``setting.baseline_keys``, which is an LLM call, so the pool a paper already has was ordered
using DeepSeek's answer even though DeepReviewer will extract its own setting downstream. That
is a real dependency between the arms and it is recorded per paper as ``baseline_source``
rather than left implicit.

**Prompts are rendered from the same constants the API judge uses**, with one adaptation:
DeepReviewer is a fine-tuned reviewer, not a function-calling model, so each tool schema is
rendered into a field-by-field instruction plus a skeleton (:func:`json_instruction`). The
system prompts and user templates are copied verbatim; only the final "use the ``submit_…``
tool" sentence is replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from experiments.common import RESULTS_ROOT
from experiments.common.corpus import Corpus, PaperRecord, add_corpus_args, corpus_from_args
from experiments.common.envelope import write_json_atomic
from experiments.p01_e2_novelty_gate import PROMPT_VERSIONS
from experiments.p01_e2_novelty_gate import evidence as EV
from experiments.p01_e2_novelty_gate import gate as G
from experiments.p01_e2_novelty_gate import setting as S
from experiments.p01_e2_novelty_gate.schemas import ADJUDICATE_TOOL, CLAIMS_TOOL, SETTING_TOOL

#: The envelope the notebook returns. Bumped when its shape changes.
SCHEMA_VERSION = "novelty-gate-run/1"

#: The bundle the notebook consumes. Bumped when *its* shape changes — the notebook checks it,
#: so an old bundle meeting a new runner fails on Colab rather than half-running.
BUNDLE_VERSION = "novelty-bundle/1"

#: The three generations, in dependency order. ``adjudicate`` needs the other two.
STAGES = ("setting", "claims", "adjudicate")

#: Candidates shown to the notebook, per paper. Lower than the pool's own 40 because
#: DeepReviewer-14B is Phi-4 based with a 16k context and the adjudication prompt already
#: carries the target's setting, its claims, and a schema. The pool is ordered
#: baselines → retrieved → cited, so truncating the tail drops the weakest evidence first —
#: and the runner truncates further if the tokenizer disagrees, recording how many it showed.
NOTEBOOK_MAX_CANDIDATES = 20


# ── tool schema → an instruction a non-tool-calling model can follow ──────────────

def _type_name(schema: dict) -> str:
    kind = schema.get("type", "any")
    if kind == "array":
        items = schema.get("items") or {}
        inner = "objects" if items.get("type") == "object" else f"{items.get('type', 'any')}s"
        bounds = ""
        if schema.get("minItems") and schema.get("maxItems"):
            bounds = f", {schema['minItems']}-{schema['maxItems']} items"
        elif schema.get("maxItems"):
            bounds = f", at most {schema['maxItems']}"
        return f"array of {inner}{bounds}"
    if schema.get("enum"):
        return "one of " + " | ".join(f'"{v}"' for v in schema["enum"])
    return str(kind)


def _fields(schema: dict, indent: int = 0) -> list[str]:
    lines = []
    for name, spec in (schema.get("properties") or {}).items():
        pad = "  " * indent
        note = " ".join((spec.get("description") or "").split())
        lines.append(f"{pad}- {name} ({_type_name(spec)})" + (f" — {note}" if note else ""))
        child = spec.get("items") if spec.get("type") == "array" else spec
        if isinstance(child, dict) and child.get("type") == "object":
            lines.extend(_fields(child, indent + 1))
    return lines


def _skeleton(schema: dict) -> Any:
    kind = schema.get("type")
    if kind == "object":
        return {name: _skeleton(spec)
                for name, spec in (schema.get("properties") or {}).items()}
    if kind == "array":
        return [_skeleton(schema.get("items") or {"type": "string"})]
    if schema.get("enum"):
        return schema["enum"][0]
    return {"boolean": False, "integer": 0, "number": 0}.get(kind, "...")


def json_instruction(tool: dict) -> str:
    """A tool schema rendered as a plain-JSON instruction.

    DeepReviewer emits prose wrapped in ``<review>`` tags; it has no function-calling
    interface, so the schema has to travel as text. Every field, every enum and every
    ``maxItems`` bound in the schema is stated, and a skeleton follows — a model that ignores
    the prose usually still copies the shape.
    """
    fn = tool["function"]
    params = fn["parameters"]
    required = ", ".join(params.get("required") or []) or "(none)"
    return "\n".join([
        "Reply with ONE JSON object and nothing else. No preamble, no explanation after it,",
        "no ``` code fence, no <review> tags.",
        "",
        f"Purpose: {' '.join((fn.get('description') or '').split())}",
        "",
        "Fields:",
        *_fields(params),
        "",
        f"All of these are required at the top level: {required}.",
        "",
        "Shape:",
        json.dumps(_skeleton(params), indent=2),
    ])


#: The tail sentence of each user template tells the API judge to call a tool. Replaced,
#: rather than the whole template rewritten, so the two judges read the same prompt.
_TOOL_SENTENCE = {
    "setting": ("Record this paper's experimental setting with the "
                "submit_experimental_setting tool.",
                "Record this paper's experimental setting."),
    "claims": ("Extract this paper's novelty claims using the submit_novelty_claims tool.",
               "Extract this paper's novelty claims."),
    # The line break inside this one is in the template and has to be matched exactly.
    "adjudicate": ("Adjudicate every claim using the submit_novelty_verdicts tool. Return "
                   "exactly one verdict per\nclaim id listed above.",
                   "Adjudicate every claim. Return exactly one verdict per\nclaim id listed "
                   "above."),
}


def _detooled(template: str, stage: str) -> str:
    tool_sentence, plain = _TOOL_SENTENCE[stage]
    if tool_sentence not in template:
        raise AssertionError(
            f"the {stage} user template no longer ends with the sentence bundle.py rewrites; "
            "update _TOOL_SENTENCE so the notebook keeps reading the same prompt")
    return template.replace(tool_sentence, plain)


def stage_prompts() -> dict[str, dict]:
    """The three prompts, ready to render, with schemas as instructions."""
    return {
        "setting": {
            "system": S.SYSTEM,
            "user_template": _detooled(S.USER_TEMPLATE, "setting"),
            "json_instruction": json_instruction(SETTING_TOOL),
            "prompt_version": PROMPT_VERSIONS["setting"],
        },
        "claims": {
            "system": G.CLAIMS_SYSTEM,
            "user_template": _detooled(G.CLAIMS_USER, "claims"),
            "json_instruction": json_instruction(CLAIMS_TOOL),
            "prompt_version": PROMPT_VERSIONS["claims"],
        },
        "adjudicate": {
            "system": G.ADJUDICATE_SYSTEM,
            "user_template": _detooled(G.ADJUDICATE_USER, "adjudicate"),
            "json_instruction": json_instruction(ADJUDICATE_TOOL),
            "prompt_version": PROMPT_VERSIONS["adjudicate"],
        },
    }


# ── the bundle ────────────────────────────────────────────────────────────────────

def _cached_gate(stem: str) -> dict:
    """The API judge's record for this paper, if one exists. Used two ways, both optional."""
    path = RESULTS_ROOT / "p01_e2_novelty_gate" / "gate" / f"{stem}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def candidate_blocks(pool: dict, limit: int) -> tuple[list[str], list[str]]:
    """The pool as the judge sees it, one block per candidate.

    A list rather than :func:`evidence.format_candidates`'s single string, because the runner
    has to fit these into a fixed context and dropping whole candidates from the tail is the
    only truncation that keeps the prompt coherent — the pool is ordered strongest-evidence
    first, so the tail is what should go.
    """
    kept = (pool.get("candidates") or [])[:limit]
    if not kept:
        return [], []
    # Rendered by the shared formatter and split back apart, rather than re-implemented, so
    # the two judges read byte-identical candidate text.
    blocks = EV.format_candidates(dict(pool, candidates=kept)).split("\n\n")
    if len(blocks) != len(kept):
        raise AssertionError(
            f"evidence.format_candidates no longer emits one blank-line-separated block per "
            f"candidate ({len(blocks)} blocks for {len(kept)} candidates); the notebook "
            f"cannot map blocks back to ids")
    return blocks, [c["candidate_id"] for c in kept]


def build_paper(paper: PaperRecord, *, max_candidates: int, claims_from_gate: bool) -> dict:
    """One paper's slice of the bundle: contexts, pool, and everything already known."""
    cached = _cached_gate(paper.stem)
    prior_setting = cached.get("setting") or {}
    keys = S.baseline_keys(prior_setting)
    pool = EV.load_or_build(paper, baseline_keys=keys)

    blocks, ids = candidate_blocks(pool, max_candidates)
    markdown = paper.markdown()

    claims_block, claims = None, None
    if claims_from_gate:
        claims = (cached.get("claims") or {}).get("claims") or []
        claims_block = G.format_claims(claims) if claims else None

    return {
        "stem": paper.stem,
        "title": paper.title or f"paper {paper.stem}",
        "setting_context": S.experiments_context(paper),
        "claim_context": G.claim_context(paper),
        "candidate_blocks": blocks,
        "candidate_ids": ids,
        "cutoff": pool.get("cutoff") or "the submission date",
        # Only present in --claims-from-gate mode, where the model adjudicates the API
        # judge's claims instead of extracting its own.
        "claims_block": claims_block,
        "claims": claims,
        "pool": {k: pool.get(k) for k in
                 ("n_total", "n_kept", "n_cited", "n_retrieved", "n_baselines",
                  "n_baselines_found", "n_baselines_sought", "n_excluded_later",
                  "n_undated", "cutoff", "venue", "truncated", "pool_version")},
        "n_candidates_in_pool": pool.get("n_kept", 0),
        "n_candidates_shipped": len(ids),
        # Pool order depends on an LLM call this notebook does not make. Say whose.
        "baseline_source": ("api_judge_setting" if keys else
                            ("none_found" if prior_setting else "no_cached_setting")),
        "markdown_sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
    }


def build_bundle(corpus: Corpus, *, max_candidates: int = NOTEBOOK_MAX_CANDIDATES,
                 claims_from_gate: bool = False) -> dict:
    papers = {}
    for paper in corpus:
        papers[paper.stem] = build_paper(paper, max_candidates=max_candidates,
                                         claims_from_gate=claims_from_gate)
    return {
        "bundle_version": BUNDLE_VERSION,
        "prompt_versions": dict(PROMPT_VERSIONS),
        "pool_version": EV.POOL_VERSION,
        "claims_source": "api_judge_gate" if claims_from_gate else "model",
        "max_candidates": max_candidates,
        "stages": stage_prompts(),
        "papers": papers,
        "corpus": corpus_descriptor(corpus),
    }


# ── the contract on what comes back ───────────────────────────────────────────────
#
# ``validate`` is vendored verbatim into ``notebook/runner.py`` and asserted equal by
# ``experiments/tests/test_p01_e2_deepreviewer_notebook.py``, so a malformed run fails on
# Colab while the GPU session still exists rather than after you get home.

REQUIRED_CONFIG_FIELDS = ("arm", "model_id", "dtype", "max_model_len", "max_input_tokens",
                          "max_output_tokens", "bundle_version", "prompt_versions",
                          "claims_source", "corpus")
REQUIRED_CORPUS_FIELDS = ("n", "stems", "markdown_sha256")
VALID_STATUSES = ("ok", "partial", "error", "empty_output", "oom", "skipped")
VALID_STAGE_STATUSES = ("ok", "unparseable", "empty_output", "error", "skipped")


def validate(envelope: Any) -> list[str]:
    """Return a list of human-readable problems. Empty list means valid."""
    problems: list[str] = []

    if not isinstance(envelope, dict):
        return ["envelope is not a JSON object"]
    if envelope.get("schema") != SCHEMA_VERSION:
        problems.append(f"schema must be {SCHEMA_VERSION!r}, got {envelope.get('schema')!r}")

    config = envelope.get("config")
    if not isinstance(config, dict):
        problems.append("config missing or not an object")
        config = {}
    for field in REQUIRED_CONFIG_FIELDS:
        if field not in config:
            problems.append(f"config.{field} missing")
    if config.get("bundle_version") not in (None, BUNDLE_VERSION):
        problems.append(f"config.bundle_version {config.get('bundle_version')!r} is not "
                        f"{BUNDLE_VERSION!r} — the notebook ran an old bundle")

    corpus = config.get("corpus") or {}
    for field in REQUIRED_CORPUS_FIELDS:
        if field not in corpus:
            problems.append(f"config.corpus.{field} missing")
    stems = corpus.get("stems") or []
    shas = corpus.get("markdown_sha256") or {}
    if stems and shas and set(stems) - set(shas):
        problems.append(f"markdown_sha256 missing entries for "
                        f"{sorted(set(stems) - set(shas))[:5]}")

    # ``adjudicate`` is the only stage whose absence loses the paper: without verdicts there
    # is no gate record to ingest, however good the other two were.
    needed = ("setting", "adjudicate") if config.get("claims_source") == "api_judge_gate" \
        else ("setting", "claims", "adjudicate")

    papers = envelope.get("papers")
    if not isinstance(papers, dict):
        problems.append("papers missing or not an object")
        papers = {}
    for stem, paper in papers.items():
        if not isinstance(paper, dict):
            problems.append(f"papers[{stem}] is not an object")
            continue
        if "stem" not in paper:
            problems.append(f"papers[{stem}].stem missing")
        status = paper.get("status")
        if status not in VALID_STATUSES:
            problems.append(f"papers[{stem}].status {status!r} not in {VALID_STATUSES}")
        stages = paper.get("stages")
        if not isinstance(stages, dict):
            problems.append(f"papers[{stem}].stages missing or not an object")
            continue
        for name, stage in stages.items():
            if name not in STAGES:
                problems.append(f"papers[{stem}].stages has unknown stage {name!r}")
                continue
            if not isinstance(stage, dict):
                problems.append(f"papers[{stem}].stages[{name}] is not an object")
                continue
            if stage.get("status") not in VALID_STAGE_STATUSES:
                problems.append(f"papers[{stem}].stages[{name}].status "
                                f"{stage.get('status')!r} invalid")
            if stage.get("status") == "ok" and not isinstance(stage.get("parsed"), dict):
                problems.append(f"papers[{stem}].stages[{name}] is ok but parsed is not "
                                f"an object")
        if status == "ok":
            for name in needed:
                if (stages.get(name) or {}).get("status") != "ok":
                    problems.append(f"papers[{stem}] status=ok but stage {name!r} is "
                                    f"{(stages.get(name) or {}).get('status')!r}")
            shown = paper.get("candidate_ids_shown")
            if not isinstance(shown, list):
                problems.append(f"papers[{stem}] status=ok but candidate_ids_shown is not a "
                                f"list — ingest cannot tell which ids the model could cite")

    if stems:
        missing = set(stems) - set(papers)
        if missing:
            problems.append(f"papers missing entries for {sorted(missing)[:5]} "
                            f"({len(missing)} total)")
    return problems


def corpus_descriptor(corpus) -> dict:
    """The ``corpus`` block, computed locally so ingest can compare against it."""
    stems, shas = [], {}
    for paper in corpus:
        if paper.markdown_path is None:
            continue
        stems.append(paper.stem)
        shas[paper.stem] = hashlib.sha256(paper.markdown().encode("utf-8")).hexdigest()
    return {"n": len(stems), "stems": stems, "markdown_sha256": shas}


def compare_corpus(local: dict, remote: dict) -> list[str]:
    """Differences between the corpus the notebook ran and the one we have locally."""
    problems = []
    local_shas, remote_shas = local.get("markdown_sha256", {}), remote.get("markdown_sha256", {})
    only_remote = set(remote_shas) - set(local_shas)
    if only_remote:
        problems.append(f"run contains papers not in the local corpus: {sorted(only_remote)[:5]}")
    mismatched = [s for s in set(local_shas) & set(remote_shas)
                  if local_shas[s] != remote_shas[s]]
    if mismatched:
        problems.append(
            f"markdown content differs for {sorted(mismatched)[:5]} "
            f"({len(mismatched)} papers) — the notebook ran a different version of the corpus")
    return problems


# ── CLI ───────────────────────────────────────────────────────────────────────────

def _estimate(paper: dict, stages: dict) -> int:
    """Rough adjudication prompt size in tokens. Chars ÷ 4 — enough to spot a paper that
    will not fit before anyone spends a GPU session on it."""
    chars = (len(stages["adjudicate"]["system"])
             + len(stages["adjudicate"]["user_template"])
             + len(stages["adjudicate"]["json_instruction"])
             + sum(len(b) for b in paper["candidate_blocks"])
             + 1200)  # the rendered setting and claims blocks, generously
    return chars // 4


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--out", type=Path, default=Path("novelty_bundle.json"))
    parser.add_argument("--max-candidates", type=int, default=NOTEBOOK_MAX_CANDIDATES,
                        help=f"Candidates shipped per paper (default {NOTEBOOK_MAX_CANDIDATES}; "
                             "the pool keeps up to 40, but a 16k model cannot read them all)")
    parser.add_argument("--claims-from-gate", action="store_true",
                        help="Ship the API judge's extracted claims and have DeepReviewer only "
                             "adjudicate them. Turns a second opinion into a paired comparison "
                             "of the judgement step, with claims and pool held fixed. Requires "
                             "a cached gate record per paper.")
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    print(f"[novelty bundle] {len(corpus)} papers · pool {EV.POOL_VERSION} · "
          f"{args.max_candidates} candidates/paper max")
    print("  building pools (arXiv metadata requests, no LLM calls)")
    payload = build_bundle(corpus, max_candidates=args.max_candidates,
                           claims_from_gate=args.claims_from_gate)

    missing = [s for s, p in payload["papers"].items()
               if args.claims_from_gate and not p["claims"]]
    if missing:
        print(f"  --claims-from-gate: no cached claims for {', '.join(sorted(missing))} — "
              f"those papers will be skipped by the notebook", file=sys.stderr)

    write_json_atomic(args.out, payload)
    size = args.out.stat().st_size

    stages = payload["stages"]
    estimates = sorted((_estimate(p, stages), s) for s, p in payload["papers"].items())
    over = [s for est, s in estimates if est > 11_000]
    no_pool = [s for s, p in payload["papers"].items() if not p["candidate_ids"]]
    unordered = [s for s, p in payload["papers"].items()
                 if p["baseline_source"] == "no_cached_setting"]

    print(f"\n[novelty bundle] → {args.out} ({size/1e6:.1f} MB)")
    print(f"  claims source: {payload['claims_source']}")
    shipped = sum(p["n_candidates_shipped"] for p in payload["papers"].values())
    in_pool = sum(p["n_candidates_in_pool"] for p in payload["papers"].values())
    print(f"  candidates shipped: {shipped} of {in_pool} in the pools")
    print(f"  adjudication prompt: median ~{estimates[len(estimates)//2][0]:,} tokens, "
          f"max ~{estimates[-1][0]:,} ({estimates[-1][1]})")
    if over:
        print(f"  *** {len(over)} paper(s) over an 11k input budget ({', '.join(over[:5])}) — "
              f"the runner will drop candidates from the tail of their pools and record how "
              f"many it showed. Lower --max-candidates to decide that here instead. ***")
    if no_pool:
        print(f"  {len(no_pool)} paper(s) have an empty candidate pool ({', '.join(no_pool[:5])})"
              f" — every claim of theirs is `unclear` by the rule, whichever judge runs")
    if unordered:
        print(f"  {len(unordered)} paper(s) have no cached setting, so their pool is unordered "
              f"by baseline ({', '.join(unordered[:5])})")
    print(f"\nNext: upload {args.out.name} to Drive and run "
          f"experiments/p01_e2_novelty_gate/notebook/deepreviewer_novelty.ipynb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
