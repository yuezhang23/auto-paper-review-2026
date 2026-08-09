"""GPU-side logic for running DeepReviewer as the novelty judge. The single source of truth.

``experiments/p01_e2_novelty_gate/build_notebook.py`` embeds this file verbatim into the
generated notebook, so the ``.ipynb`` is a build artifact and cannot drift from the code
reviewed here.

**This notebook only generates.** It reads a bundle built by ``bundle.py`` — every prompt,
every paper context and the whole candidate pool are already inside it — runs three passes,
and writes the raw generations plus whatever JSON could be parsed out of them. Nothing is
adjudicated here: ids are matched, verdicts are repaired and support is computed locally by
``ingest.py``, through the *same* functions the API judge's records went through. That split
is deliberate. The conservative repair rule ("if the evidence gate is not met, do not output
`supported`") is the contract this whole package is about, and a second implementation of it
on Colab would be a second chance to get it wrong.

Three passes, not three prompts per paper in one go: ``adjudicate`` needs the model's own
``setting`` and ``claims`` answers rendered into its prompt, so the batches are staged.

Four things worth knowing before reading:

**DeepReviewer has no function-calling interface.** It is a fine-tuned reviewer that emits
prose in ``<review>`` tags. The bundle carries each tool schema rendered as a field list and a
skeleton, and :func:`extract_json` digs the object back out of whatever wrapping arrives —
code fences, a preamble, a trailing second object, or ``<review>`` tags around the lot.

**A stage gets two attempts.** The second appends a terse reminder to return only JSON.
Cheap next to losing a paper, and the attempt count is recorded so a model that needs the
retry every time is visible rather than merely slow.

**Candidates are dropped from the tail, never head-truncated.** The pool is ordered
baselines → retrieved → cited, so the tail is the weakest evidence. Cutting mid-abstract would
hand the judge a candidate it cannot assess and an id it can still cite. Every paper records
``candidate_ids_shown``; ingest accepts citations to exactly those.

**vLLM is constructed directly** rather than through upstream's ``DeepReviewer`` class, which
hardcodes ``max_model_len=90000`` — more than Phi-4's 16k context, so vLLM refuses to start.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Sequence

SCHEMA_VERSION = "novelty-gate-run/1"
BUNDLE_VERSION = "novelty-bundle/1"

STAGES = ("setting", "claims", "adjudicate")

#: Appended on the second attempt when the first produced no parseable object.
RETRY_NUDGE = ("\n\nYour previous answer could not be parsed. Output the JSON object only — "
               "start with { and end with }. No other text.")


# ── digging JSON out of a prose model's answer ────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_TAG_RE = re.compile(r"</?(?:review|meta_review|think|answer)>", re.IGNORECASE)


def _balanced(text: str, start: int) -> str | None:
    """The complete ``{...}`` beginning at ``start``, respecting strings and escapes."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json(text: str) -> dict | None:
    """The first complete JSON object in a generation, or ``None``.

    Tolerant on purpose, because every wrapping below was observed rather than imagined: a
    ```` ```json ```` fence, a sentence of preamble, ``<review>`` tags left over from the
    fine-tune, and a second object glued on after a complete first one. A truncated object —
    the generation ran out of tokens mid-value — is not recoverable and returns ``None``, so
    the caller retries instead of caching half an answer.
    """
    if not text:
        return None
    fenced = _FENCE_RE.search(text)
    body = fenced.group(1) if fenced else _TAG_RE.sub(" ", text)
    start = body.find("{")
    while start != -1:
        candidate = _balanced(body, start)
        if candidate:
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict):
                return value
        start = body.find("{", start + 1)
    return None


# ── rendering the prompts (kept identical to the repo-side formatters) ────────────
#
# ``format_setting`` and ``format_claims`` mirror ``setting.py`` / ``gate.py``. They have to
# live here because the adjudication prompt is built from the model's *own* stage-1 and
# stage-2 answers, which do not exist until the GPU run is under way. The test
# ``test_p01_e2_deepreviewer_notebook.py`` asserts these produce byte-identical output to the
# repo-side originals — if they drift, the two judges stop reading the same prompt.

def format_setting(setting: dict) -> str:
    if not setting:
        return "(the target paper's experimental setting could not be extracted)"
    datasets = ", ".join(setting.get("datasets") or []) or "(none reported)"
    compared = ", ".join(setting.get("compared_against") or []) or "(none identified)"
    return (f"TASK: {setting.get('task') or '(unstated)'}\n"
            f"DATASETS / BENCHMARKS: {datasets}\n"
            f"PRIMARY METRIC: {setting.get('primary_metric') or '(unstated)'}\n"
            f"BASELINES THE PAPER RUNS AGAINST: {compared}")


def format_claims(claims: Sequence[dict]) -> str:
    return "\n\n".join(
        f"[{c['claim_id']}] ({c.get('claim_type')}, {c.get('strength')}) {c['claim']}\n"
        f"    core mechanism: {c.get('core_mechanism') or '(unstated)'}\n"
        f"    setting: {c.get('setting') or '(unstated)'}"
        for c in claims)


def normalize_setting(raw: dict) -> dict:
    """Just enough of ``setting.normalize`` to render the adjudication prompt.

    The authoritative normalization runs locally at ingest. This exists only because
    :func:`format_setting` needs ``compared_against``, which the model does not emit.
    """
    baselines = [b for b in (raw.get("baselines") or [])
                 if isinstance(b, dict) and b.get("name")]
    return {
        "task": (raw.get("task") or "").strip(),
        "datasets": [d for d in (raw.get("datasets") or []) if isinstance(d, str) and d.strip()],
        "primary_metric": (raw.get("primary_metric") or "").strip(),
        "compared_against": [b["name"] for b in baselines
                             if b.get("role") == "compared_against"],
    }


def number_claims(raw: dict) -> list[dict]:
    """``C01…`` ids, assigned by us and never by the model.

    Mirrors ``gate.normalize_claims``' id assignment, which ingest redoes authoritatively.
    Done here too because the adjudication prompt lists claims by id and the model has to be
    able to answer with the same ones.
    """
    out = []
    for i, item in enumerate(raw.get("claims") or [], start=1):
        if not isinstance(item, dict) or not (item.get("claim") or "").strip():
            continue
        out.append({**item, "claim_id": f"C{i:02d}", "claim": item["claim"].strip()})
    return out


# ── fitting a prompt into the context window ──────────────────────────────────────

def fit_text(text: str, tokenizer, budget: int) -> tuple[str, bool]:
    """Head-truncate a paper context to ``budget`` tokens."""
    tokens = tokenizer.encode(text)
    if len(tokens) <= budget:
        return text, False
    return tokenizer.decode(tokens[:budget]), True


def fit_candidates(blocks: Sequence[str], ids: Sequence[str], tokenizer,
                   budget: int) -> tuple[str, list[str], bool]:
    """As many whole candidates as fit, from the strongest end of the pool.

    Returns the rendered block, the ids actually shown, and whether anything was dropped.
    Whole candidates only: a half-rendered abstract is a candidate the judge cannot assess
    but can still cite by id, which is precisely the failure the id checking exists to catch.
    """
    kept: list[str] = []
    kept_ids: list[str] = []
    used = 0
    for block, cid in zip(blocks, ids):
        cost = len(tokenizer.encode(block)) + 2
        if kept and used + cost > budget:
            break
        used += cost
        kept.append(block)
        kept_ids.append(cid)
    text = "\n\n".join(kept) or "(no candidate prior work could be resolved for this paper)"
    return text, kept_ids, len(kept) < len(blocks)


def build_prompt(bundle: dict, stem: str, stage: str, paper_state: dict, tokenizer,
                 max_input_tokens: int) -> dict | None:
    """The system + user text for one paper at one stage, already fitted to the window.

    ``None`` means the stage cannot run — the model's earlier answer is missing, or
    ``--claims-from-gate`` was used and this paper had no cached claims.
    """
    spec = bundle["stages"][stage]
    paper = bundle["papers"][stem]
    system = spec["system"]
    instruction = spec["json_instruction"]
    # The instruction and the system prompt are fixed overhead; whatever is left is the
    # paper's.
    overhead = len(tokenizer.encode(system)) + len(tokenizer.encode(instruction)) + 64

    if stage in ("setting", "claims"):
        key = "setting_context" if stage == "setting" else "claim_context"
        text, truncated = fit_text(paper[key], tokenizer,
                                   max(256, max_input_tokens - overhead - 32))
        user = spec["user_template"].format(title=paper["title"], text=text)
        return {"system": system, "user": f"{user}\n\n{instruction}",
                "input_truncated": truncated, "candidate_ids_shown": None}

    setting = paper_state.get("setting_normalized")
    claims = paper_state.get("claims_numbered")
    if setting is None or not claims:
        return None
    setting_block = format_setting(setting)
    claims_block = format_claims(claims)
    spent = overhead + len(tokenizer.encode(setting_block)) + len(tokenizer.encode(claims_block))
    candidates, shown, dropped = fit_candidates(
        paper["candidate_blocks"], paper["candidate_ids"], tokenizer,
        max(256, max_input_tokens - spent - 128))
    user = spec["user_template"].format(
        title=paper["title"], setting=setting_block, claims=claims_block,
        cutoff=paper["cutoff"], candidates=candidates)
    return {"system": system, "user": f"{user}\n\n{instruction}",
            "input_truncated": dropped, "candidate_ids_shown": shown}


# ── engine ────────────────────────────────────────────────────────────────────────

def build_engine(model_id: str, *, dtype: str = "bfloat16", max_model_len: int = 16384,
                 quantization: str | None = None, seed: int = 0,
                 gpu_memory_utilization: float = 0.90):
    from vllm import LLM

    kwargs: dict[str, Any] = dict(
        model=model_id, dtype=dtype, max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=1, seed=seed, trust_remote_code=True,
    )
    if quantization:
        kwargs["quantization"] = quantization
    return LLM(**kwargs)


def load_bundle(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        bundle = json.load(fh)
    version = bundle.get("bundle_version")
    if version != BUNDLE_VERSION:
        raise ValueError(f"bundle_version {version!r} but this runner expects "
                         f"{BUNDLE_VERSION!r}; rebuild it with "
                         f"`python -m experiments.p01_e2_novelty_gate.bundle`")
    for field in ("stages", "papers", "corpus", "claims_source"):
        if field not in bundle:
            raise ValueError(f"bundle is missing {field!r}")
    return bundle


def atomic_write_json(path: str, payload: Any) -> None:
    """Written after every batch, so a Colab disconnect never loses completed work."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_or_new(path: str, config: dict) -> dict:
    """Resume: keep papers already finished, redo everything else."""
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                envelope = json.load(fh)
            envelope["config"] = {**config,
                                  **{k: v for k, v in envelope.get("config", {}).items()
                                     if k in ("started_at",)}}
            envelope["papers"] = {s: p for s, p in envelope.get("papers", {}).items()
                                  if p.get("status") == "ok"}
            print(f"resuming: {len(envelope['papers'])} papers already complete")
            return envelope
        except Exception as exc:                                        # noqa: BLE001
            print(f"could not resume from {path} ({exc}); starting fresh")
    return {"schema": SCHEMA_VERSION, "config": config, "papers": {}, "summary": {}}


# ── the run loop ──────────────────────────────────────────────────────────────────

def _generate(llm, tokenizer, prompts: list[dict], sampling):
    rendered = [tokenizer.apply_chat_template(
        [{"role": "system", "content": p["system"]},
         {"role": "user", "content": p["user"]}],
        tokenize=False, add_generation_prompt=True) for p in prompts]
    return llm.generate(rendered, sampling)


def run(llm, tokenizer, bundle: dict, config: dict, out_path: str, *,
        batch_size: int = 4) -> dict:
    """Three staged passes over every paper, writing durably after each batch."""
    from vllm import SamplingParams

    envelope = load_or_new(out_path, config)
    envelope["config"].setdefault(
        "started_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    from_gate = bundle["claims_source"] == "api_judge_gate"
    stages = ("setting", "adjudicate") if from_gate else STAGES

    todo = [s for s in bundle["papers"] if s not in envelope["papers"]]
    print(f"{len(todo)} papers × {len(stages)} stages, batch size {batch_size}")

    sampling = SamplingParams(temperature=config.get("temperature", 0.3),
                              top_p=config.get("top_p", 0.95),
                              max_tokens=config["max_output_tokens"],
                              seed=config.get("seed", 0))
    # Per-paper working state across the three passes. Not written out: the parsed objects
    # already are, and this is only what the next prompt needs.
    state: dict[str, dict] = {s: {} for s in todo}
    for stem in todo:
        envelope["papers"][stem] = {"stem": stem, "status": "partial", "stages": {},
                                    "candidate_ids_shown": None}
        if from_gate:
            state[stem]["claims_numbered"] = bundle["papers"][stem].get("claims") or []

    started = time.monotonic()
    for stage in stages:
        pending = []
        for stem in todo:
            prompt = build_prompt(bundle, stem, stage, state[stem], tokenizer,
                                  config["max_input_tokens"])
            if prompt is None:
                envelope["papers"][stem]["stages"][stage] = {
                    "status": "skipped",
                    "note": "an earlier stage produced nothing to build this prompt from",
                }
                continue
            pending.append((stem, prompt))
        print(f"\n── stage {stage}: {len(pending)} papers")

        i = 0
        while i < len(pending):
            chunk = pending[i:i + batch_size]
            t0 = time.monotonic()
            try:
                outputs = _generate(llm, tokenizer, [p for _, p in chunk], sampling)
            except Exception as exc:                                    # noqa: BLE001 - OOM
                if batch_size > 1:
                    print(f"  batch failed ({type(exc).__name__}); halving batch size")
                    batch_size = max(1, batch_size // 2)
                    continue
                for stem, _ in chunk:
                    envelope["papers"][stem]["stages"][stage] = {
                        "status": "oom", "error": f"{type(exc).__name__}: {exc}"}
                    envelope["papers"][stem]["status"] = "oom"
                atomic_write_json(out_path, envelope)
                i += len(chunk)
                continue
            elapsed = (time.monotonic() - t0) / max(1, len(chunk))

            retry = []
            for (stem, prompt), output in zip(chunk, outputs):
                record = _record(prompt, output, tokenizer, attempts=1)
                envelope["papers"][stem]["stages"][stage] = record
                if record["status"] == "ok":
                    _advance(state[stem], stage, record["parsed"])
                    if stage == "adjudicate":
                        envelope["papers"][stem]["candidate_ids_shown"] = \
                            prompt["candidate_ids_shown"]
                else:
                    retry.append((stem, {**prompt, "user": prompt["user"] + RETRY_NUDGE}))

            if retry:
                print(f"  retrying {len(retry)} unparseable generation(s)")
                try:
                    again = _generate(llm, tokenizer, [p for _, p in retry], sampling)
                except Exception as exc:                                # noqa: BLE001
                    print(f"  retry batch failed ({type(exc).__name__}); keeping first answers")
                    again = []
                for (stem, prompt), output in zip(retry, again):
                    record = _record(prompt, output, tokenizer, attempts=2)
                    if record["status"] == "ok":
                        envelope["papers"][stem]["stages"][stage] = record
                        _advance(state[stem], stage, record["parsed"])
                        if stage == "adjudicate":
                            envelope["papers"][stem]["candidate_ids_shown"] = \
                                prompt["candidate_ids_shown"]
                    else:
                        envelope["papers"][stem]["stages"][stage]["attempts"] = 2

            atomic_write_json(out_path, envelope)
            done = min(i + len(chunk), len(pending))
            ok = sum(1 for stem, _ in pending[:done]
                     if (envelope["papers"][stem]["stages"].get(stage) or {}
                         ).get("status") == "ok")
            print(f"  {done}/{len(pending)} · {ok} parsed · {elapsed:.0f}s/paper")
            i += len(chunk)

    for stem in todo:
        paper = envelope["papers"][stem]
        if paper["status"] == "oom":
            continue
        paper["status"] = "ok" if all(
            (paper["stages"].get(s) or {}).get("status") == "ok" for s in stages) else "partial"

    envelope["summary"] = summarize(envelope, stages)
    envelope["summary"]["total_runtime_s"] = round(time.monotonic() - started, 1)
    envelope["config"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(out_path, envelope)
    return envelope


def _record(prompt: dict, output, tokenizer, *, attempts: int) -> dict:
    text = output.outputs[0].text if output.outputs else ""
    parsed = extract_json(text)
    if not text.strip():
        status = "empty_output"
    elif parsed is None:
        status = "unparseable"
    else:
        status = "ok"
    return {
        "status": status,
        "attempts": attempts,
        "input_tokens": len(tokenizer.encode(prompt["user"])) +
                        len(tokenizer.encode(prompt["system"])),
        "output_tokens": len(output.outputs[0].token_ids) if output.outputs else 0,
        "input_truncated": prompt["input_truncated"],
        "raw_text": text,
        "parsed": parsed,
    }


def _advance(state: dict, stage: str, parsed: dict) -> None:
    """Carry a parsed answer forward into the next stage's prompt."""
    if stage == "setting":
        state["setting_normalized"] = normalize_setting(parsed)
    elif stage == "claims":
        state["claims_numbered"] = number_claims(parsed)


def summarize(envelope: dict, stages: Sequence[str]) -> dict:
    papers = envelope.get("papers", {})

    def stage_count(stage: str, status: str) -> int:
        return sum(1 for p in papers.values()
                   if (p.get("stages", {}).get(stage) or {}).get("status") == status)

    return {
        "n_papers": len(papers),
        "n_ok": sum(1 for p in papers.values() if p.get("status") == "ok"),
        "n_partial": sum(1 for p in papers.values() if p.get("status") == "partial"),
        "n_oom": sum(1 for p in papers.values() if p.get("status") == "oom"),
        "per_stage": {s: {"ok": stage_count(s, "ok"),
                          "unparseable": stage_count(s, "unparseable"),
                          "empty": stage_count(s, "empty_output"),
                          "skipped": stage_count(s, "skipped")} for s in stages},
        "n_retried": sum(1 for p in papers.values() for s in p.get("stages", {}).values()
                         if s.get("attempts", 1) > 1),
        "n_candidates_dropped": sum(
            1 for p in papers.values()
            if (p.get("stages", {}).get("adjudicate") or {}).get("input_truncated")),
    }


# ── validation (kept byte-identical to bundle.py's validate) ──────────────────────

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
