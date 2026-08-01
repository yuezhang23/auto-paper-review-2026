"""GPU-side logic for the DeepReviewer baseline. The single source of truth.

``experiments/deepreviewer/build_notebook.py`` embeds this file verbatim into the generated
notebook, so the ``.ipynb`` is a build artifact and cannot drift from the code reviewed here.

Two decisions worth knowing before reading:

**vLLM is constructed directly rather than through upstream's ``DeepReviewer`` class.** That
class hardcodes ``max_model_len=90000``; DeepReviewer-14B is Phi-4 based with a 16k context,
so vLLM rejects it outright. The system prompt and output parser below are faithful
reimplementations of upstream's, kept deliberately small so they can be checked against the
original.

**Every paper is truncated.** A 16k window against a corpus whose median paper is ~22k
tokens means the model sees strictly less of each paper than our pipeline does. That is a
capability confound, not a fair fight, and it is recorded per paper (``input_truncated``,
``orig_input_tokens``) so the comparison report can say so rather than quietly claim a win.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "deepreviewer-run/1"

MODES = {
    "Fast Mode": "fast",
    "Standard Mode": "standard",
    "Best Mode": "best",
}

#: Headings that begin the non-body tail. Cut here first — a bibliography is the least
#: useful thing to spend a scarce context window on.
_TAIL_RE = re.compile(
    r"^\s{0,3}#{1,4}\s*(?:[A-Z]|\d+)?[.\s]*"
    r"(references|bibliography|appendix|appendices|acknowledgements?|acknowledgments?)\b",
    re.IGNORECASE | re.MULTILINE,
)


# ── prompt (faithful to upstream ai_researcher/deep_reviewer.py) ──────────────────

def system_prompt(mode: str = "Standard Mode", reviewer_num: int = 4) -> str:
    kind = MODES.get(mode, "standard")
    if kind == "fast":
        return (
            "You are an expert academic reviewer. Read the paper and produce a concise "
            "review: a summary, numeric scores, and the key points for and against.\n\n"
            "Wrap the review in <review></review> tags. Inside, give <summary></summary>, "
            "<strengths></strengths>, <weaknesses></weaknesses>, and a <rating></rating> "
            "from 1 to 10."
        )
    if kind == "best":
        return (
            "You are an expert academic reviewer performing a comprehensive assessment. "
            "Analyse the paper in depth, consider related work, and produce a thorough "
            "review.\n\n"
            f"Simulate {reviewer_num} independent reviewers. Wrap each in "
            "<review></review> tags with <summary></summary>, <strengths></strengths>, "
            "<weaknesses></weaknesses>, <questions></questions>, <soundness></soundness>, "
            "<presentation></presentation>, <contribution></contribution> and "
            "<rating></rating> (1-10). Then give a <meta_review></meta_review> with the same "
            "fields plus a final <decision></decision> of Accept or Reject."
        )
    return (
        f"You are an expert academic reviewer. Simulate {reviewer_num} independent reviewers "
        "assessing this paper from different perspectives, then reconcile them.\n\n"
        "Wrap each reviewer in <review></review> tags containing <summary></summary>, "
        "<strengths></strengths>, <weaknesses></weaknesses>, <questions></questions>, "
        "<soundness></soundness>, <presentation></presentation>, "
        "<contribution></contribution> and <rating></rating> (1-10). Then give a "
        "<meta_review></meta_review> with <summary></summary>, <strengths></strengths>, "
        "<weaknesses></weaknesses>, <questions></questions> and <rating></rating>, followed "
        "by <decision></decision> containing exactly Accept or Reject."
    )


def user_prompt(paper_markdown: str) -> str:
    return f"Please review the following paper.\n\n{paper_markdown}"


# ── output parsing ────────────────────────────────────────────────────────────────

def _tag(text: str, name: str) -> str | None:
    m = re.search(rf"<{name}>(.*?)</{name}>", text or "", re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def _num(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(m.group(0)) if m else None


def parse_review(text: str) -> dict:
    """Split the generation into reviewers, a meta-review, and a decision.

    Tolerant by design: a truncated or malformed generation should degrade to fewer parsed
    fields, not to an exception that loses the whole paper.
    """
    reviews = []
    for i, block in enumerate(re.findall(r"<review>(.*?)</review>", text or "",
                                         re.DOTALL | re.IGNORECASE), 1):
        reviews.append({
            "reviewer_id": i,
            "text": block.strip(),
            "summary": _tag(block, "summary"),
            "strengths": _tag(block, "strengths"),
            "weaknesses": _tag(block, "weaknesses"),
            "questions": _tag(block, "questions"),
            "soundness": _num(_tag(block, "soundness")),
            "presentation": _num(_tag(block, "presentation")),
            "contribution": _num(_tag(block, "contribution")),
            "rating": _num(_tag(block, "rating")),
        })

    meta_block = _tag(text, "meta_review")
    meta = None
    if meta_block:
        meta = {
            "content": meta_block,
            "summary": _tag(meta_block, "summary"),
            "strengths": _tag(meta_block, "strengths"),
            "weaknesses": _tag(meta_block, "weaknesses"),
            "questions": _tag(meta_block, "questions"),
            "suggestions": _tag(meta_block, "suggestions"),
            "rating": _num(_tag(meta_block, "rating")),
        }

    decision = _tag(text, "decision")
    if decision:
        decision = "Accept" if "accept" in decision.lower() else "Reject"

    return {"reviews": reviews, "meta_review": meta, "decision": decision}


# ── truncation ────────────────────────────────────────────────────────────────────

def truncate_paper(markdown: str, tokenizer, max_input_tokens: int) -> dict:
    """Drop the references/appendix tail, then head-truncate to the token budget."""
    original_tokens = len(tokenizer.encode(markdown))
    body = markdown
    m = _TAIL_RE.search(markdown)
    if m:
        body = markdown[:m.start()].rstrip()

    tokens = tokenizer.encode(body)
    if len(tokens) <= max_input_tokens:
        return {"text": body, "input_tokens": len(tokens),
                "orig_input_tokens": original_tokens,
                "input_truncated": len(tokens) < original_tokens,
                "strategy": "drop_refs_appendix" if m else "none"}

    truncated = tokenizer.decode(tokens[:max_input_tokens])
    return {"text": truncated, "input_tokens": max_input_tokens,
            "orig_input_tokens": original_tokens, "input_truncated": True,
            "strategy": "drop_refs_appendix_then_head"}


# ── engine ────────────────────────────────────────────────────────────────────────

def build_engine(model_id: str, *, dtype: str = "bfloat16", max_model_len: int = 16384,
                 quantization: str | None = None, seed: int = 0,
                 gpu_memory_utilization: float = 0.90):
    """Construct vLLM directly.

    Upstream's ``DeepReviewer`` wrapper hardcodes ``max_model_len=90000``, which exceeds
    Phi-4's 16k context and makes vLLM refuse to start — hence building it here.
    """
    from vllm import LLM

    kwargs: dict[str, Any] = dict(
        model=model_id, dtype=dtype, max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=1, seed=seed, trust_remote_code=True,
    )
    if quantization:
        kwargs["quantization"] = quantization
    return LLM(**kwargs)


# ── the run loop ──────────────────────────────────────────────────────────────────

def load_corpus(corpus_dir: str, stems: Sequence[str] | None = None) -> dict[str, str]:
    import glob
    out = {}
    for path in sorted(glob.glob(os.path.join(corpus_dir, "*.md"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stems and stem not in stems:
            continue
        with open(path, encoding="utf-8") as fh:
            out[stem] = fh.read()
    return out


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_json(path: str, payload: Any) -> None:
    """Written after every batch, so a Colab disconnect never loses completed work."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def new_envelope(config: dict) -> dict:
    return {"schema": SCHEMA_VERSION, "config": config, "papers": {}, "summary": {}}


def load_or_new(path: str, config: dict) -> dict:
    """Resume: reuse papers already marked ok, redo everything else."""
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                envelope = json.load(fh)
            envelope["config"] = {**config, **{k: v for k, v in envelope["config"].items()
                                               if k in ("started_at",)}}
            envelope["papers"] = {s: p for s, p in envelope.get("papers", {}).items()
                                  if p.get("status") == "ok"}
            print(f"resuming: {len(envelope['papers'])} papers already complete")
            return envelope
        except Exception as exc:
            print(f"could not resume from {path} ({exc}); starting fresh")
    return new_envelope(config)


def run(llm, tokenizer, corpus: dict[str, str], config: dict, out_path: str, *,
        batch_size: int = 4) -> dict:
    """Generate reviews for every paper, writing durably after each batch."""
    from vllm import SamplingParams

    envelope = load_or_new(out_path, config)
    envelope["config"].setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    todo = [s for s in corpus if s not in envelope["papers"]]
    print(f"{len(todo)} papers to generate, batch size {batch_size}")

    sampling = SamplingParams(temperature=config.get("temperature", 0.4),
                              top_p=config.get("top_p", 0.95),
                              max_tokens=config["max_output_tokens"],
                              seed=config.get("seed", 0))
    system = system_prompt(config["mode"], config.get("reviewer_num", 4))
    started = time.monotonic()

    i = 0
    while i < len(todo):
        chunk = todo[i:i + batch_size]
        prepared = {s: truncate_paper(corpus[s], tokenizer, config["max_input_tokens"])
                    for s in chunk}
        prompts = [tokenizer.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user_prompt(prepared[s]["text"])}],
            tokenize=False, add_generation_prompt=True) for s in chunk]

        t0 = time.monotonic()
        try:
            outputs = llm.generate(prompts, sampling)
        except Exception as exc:            # noqa: BLE001 - usually CUDA OOM
            if batch_size > 1:
                print(f"  batch failed ({type(exc).__name__}); halving batch size and retrying")
                batch_size = max(1, batch_size // 2)
                continue
            for s in chunk:
                envelope["papers"][s] = {"stem": s, "status": "oom",
                                         "error": f"{type(exc).__name__}: {exc}",
                                         **{k: v for k, v in prepared[s].items() if k != "text"}}
            atomic_write_json(out_path, envelope)
            i += len(chunk)
            continue

        elapsed = (time.monotonic() - t0) / max(1, len(chunk))
        for stem, output in zip(chunk, outputs):
            text = output.outputs[0].text if output.outputs else ""
            envelope["papers"][stem] = {
                "stem": stem,
                "status": "ok" if text.strip() else "empty_output",
                "error": None,
                "input_tokens": prepared[stem]["input_tokens"],
                "orig_input_tokens": prepared[stem]["orig_input_tokens"],
                "input_truncated": prepared[stem]["input_truncated"],
                "output_tokens": len(output.outputs[0].token_ids) if output.outputs else 0,
                "elapsed_s": round(elapsed, 2),
                "raw_text": text,
                "parsed": parse_review(text),
            }
        atomic_write_json(out_path, envelope)
        done = len(envelope["papers"])
        print(f"  {done}/{len(corpus)} done ({elapsed:.0f}s/paper)")
        i += len(chunk)

    papers = envelope["papers"]
    envelope["summary"] = {
        "n_papers": len(papers),
        "n_ok": sum(1 for p in papers.values() if p.get("status") == "ok"),
        "n_error": sum(1 for p in papers.values() if p.get("status") in ("error", "oom")),
        "n_empty": sum(1 for p in papers.values() if p.get("status") == "empty_output"),
        "n_truncated": sum(1 for p in papers.values() if p.get("input_truncated")),
        "total_runtime_s": round(time.monotonic() - started, 1),
    }
    envelope["config"]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_write_json(out_path, envelope)
    return envelope


# ── validation (kept byte-identical to experiments/deepreviewer/contract.py) ──────

REQUIRED_CONFIG_FIELDS = ("arm", "model_id", "mode", "dtype", "max_model_len",
                          "max_input_tokens", "max_output_tokens", "corpus")
REQUIRED_CORPUS_FIELDS = ("n", "stems", "markdown_sha256")
REQUIRED_PAPER_FIELDS = ("stem", "status")
VALID_STATUSES = ("ok", "error", "empty_output", "oom", "skipped")


def validate(envelope: Any) -> list[str]:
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
    corpus = config.get("corpus") or {}
    for field in REQUIRED_CORPUS_FIELDS:
        if field not in corpus:
            problems.append(f"config.corpus.{field} missing")
    stems = corpus.get("stems") or []
    shas = corpus.get("markdown_sha256") or {}
    if stems and shas and set(stems) - set(shas):
        problems.append(f"markdown_sha256 missing entries for {sorted(set(stems) - set(shas))[:5]}")
    papers = envelope.get("papers")
    if not isinstance(papers, dict):
        problems.append("papers missing or not an object")
        papers = {}
    for stem, paper in papers.items():
        if not isinstance(paper, dict):
            problems.append(f"papers[{stem}] is not an object")
            continue
        for field in REQUIRED_PAPER_FIELDS:
            if field not in paper:
                problems.append(f"papers[{stem}].{field} missing")
        if paper.get("status") not in VALID_STATUSES:
            problems.append(f"papers[{stem}].status {paper.get('status')!r} invalid")
        if paper.get("status") == "ok":
            if not (paper.get("raw_text") or "").strip():
                problems.append(f"papers[{stem}] status=ok but raw_text is empty")
            if not isinstance(paper.get("parsed"), dict):
                problems.append(f"papers[{stem}] status=ok but parsed is not an object")
    if stems:
        missing = set(stems) - set(papers)
        if missing:
            problems.append(f"papers missing entries for {sorted(missing)[:5]} "
                            f"({len(missing)} total)")
    return problems
