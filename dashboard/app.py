"""
Backend for the paper analytics dashboard — three windows, one thin HTTP layer.

The dashboard does not run the review pipeline. It does exactly two cheap things and
otherwise reads what is already on disk:

* **parse** an uploaded paper with Module 2's deterministic splitter
  (:func:`review_pipeline.modules.sections.extract_sections`) — no LLM call, no API key, no
  cost. A PDF is read through its text layer only; a scanned PDF needs the GPU OCR stage and
  is reported as such rather than silently mis-parsed.
* **accept a prior-work PDF** into ``prior_work/``, and show which of the four registry slots
  it currently fills.

Everything in the third window is served straight out of ``experiments/results/`` by
:mod:`dashboard.results`, so it reflects the last experiment run with no copy step in
between — including packages registered after this file was written, which are discovered
from disk. Markdown reports are rendered to HTML here rather than in the browser, which
keeps the frontend dependency-free.

Nothing is cached: every request re-reads the directory, so a run that finishes while the
page is open is one reload away rather than one restart away.

Run it with::

    python -m dashboard            # http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from dashboard import results
from experiments import registry
from experiments.common import REPO_ROOT, RESULTS_ROOT
from review_pipeline.modules.sections import extract_sections

STATIC_DIR = Path(__file__).parent / "static"
PRIOR_WORK_DIR = REPO_ROOT / "prior_work"

#: Upload limits — a dashboard on a laptop, not a service.
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MARKDOWN_SUFFIXES = {".md", ".mmd", ".markdown", ".txt"}

app = FastAPI(title="Paper analytics dashboard")


# ── window 1: parse a paper ───────────────────────────────────────────────────────

#: Section titles that appear unnumbered in nearly every paper.
_NAMED_SECTIONS = (
    r"abstract|introduction|related\s*work|background|preliminaries|methods?|methodology|"
    r"approach|experiments?|experimental\s*setup|results?|evaluation|discussion|limitations|"
    r"conclusions?|references|bibliography|acknowledge?ments?|appendix|ethics\s*statement|"
    r"reproducibility\s*statement|broader\s*impacts?"
)
_RE_NAMED = re.compile(rf"^(?:\d{{1,2}}\.?\s+)?({_NAMED_SECTIONS})$", re.IGNORECASE)
_RE_NUMBERED = re.compile(r"^\d{1,2}\.?\s+[A-Z][^.!?]{2,70}$")
_RE_SUBNUMBERED = re.compile(r"^\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\.?\s+[A-Za-z][^.!?]{2,70}$")
_RE_APPENDIX_LETTER = re.compile(r"^[A-H]\.?\s+[A-Z][^.!?]{2,70}$")
_RE_ALLCAPS = re.compile(r"^(?:\d{1,2}\.?\s+)?[A-Z][A-Z0-9 \-:&/']{2,60}$")
#: The ICLR/NeurIPS line-number gutter, extracted as a column of bare integers.
_RE_GUTTER = re.compile(r"^\d{1,4}$")


def _promote_headings(text: str) -> str:
    """Mark the section headings a PDF's text layer leaves as ordinary lines.

    A PDF carries no markdown, so Module 2's splitter — which keys on ``##`` — would see the
    whole paper as one section. Papers are formulaic enough that their headings can be
    recognized by shape: a number then a capitalized phrase, a small-caps title, or one of
    the standard unnumbered names. Anything not recognized simply stays body text, so the
    worst case is the single-section fallback we would have had anyway.
    """
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or _RE_GUTTER.match(s):
            continue  # blank, or a line-number from the review template's gutter
        if s.startswith("#"):
            out.append(" " + s)  # '#' is literal here — don't let it become a heading
        elif _RE_NAMED.match(s) or _RE_NUMBERED.match(s) or _RE_APPENDIX_LETTER.match(s):
            out.append(f"## {s}")
        elif _RE_SUBNUMBERED.match(s):
            out.append(f"### {s}")
        elif _RE_ALLCAPS.match(s) and len(s.split()) <= 8:
            out.append(f"## {s}")
        else:
            out.append(line)
    return "\n".join(out)


def _pdf_to_markdownish_text(data: bytes) -> str:
    """The PDF's text layer, with its section headings promoted to markdown.

    Deliberately *not* OCR: the real pipeline reaches for DeepSeek-OCR (and a GPU) for that.
    Digital-native papers carry a text layer good enough to see the section skeleton, which
    is all this window promises.
    """
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return _promote_headings("\n\n".join(p for p in pages if p))


def _headingless(text: str) -> bool:
    return not re.search(r"^#{1,3}\s+\S", text, flags=re.MULTILINE)


@app.post("/api/parse")
async def parse_paper(file: UploadFile = File(...)) -> JSONResponse:
    """Upload → major-section structure. Same splitter Module 2 uses in the real pipeline."""
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")

    name = Path(file.filename or "upload").name
    suffix = Path(name).suffix.lower()
    notes: list[str] = []

    if suffix == ".pdf":
        try:
            text = _pdf_to_markdownish_text(raw)
        except Exception as exc:  # a corrupt or encrypted PDF
            raise HTTPException(422, f"Could not read the PDF: {exc}") from exc
        if len(text.strip()) < 500:
            raise HTTPException(
                422,
                "This PDF has no usable text layer — it looks scanned. The pipeline handles "
                "that case with the DeepSeek-OCR stage, which needs a GPU; convert it with "
                "`python -m review_pipeline.main --pdf …` and upload the markdown here.",
            )
        notes.append(
            "Read from the PDF text layer, not OCR, with headings recognized by shape. "
            "Expect it to be rougher than pipeline markdown — run the paper through "
            "`--pdf` for the real conversion."
        )
    elif suffix in MARKDOWN_SUFFIXES:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
            notes.append("Some bytes were not valid UTF-8 and were replaced.")
    else:
        raise HTTPException(
            415, f"Unsupported file type '{suffix or name}'. Upload .md, .mmd or .pdf."
        )

    if _headingless(text):
        notes.append(
            "No markdown headings were found, so the whole document is one section. "
            "Pipeline markdown marks major sections with `##`."
        )

    sections = extract_sections(text)["sections"]
    figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)

    return JSONResponse(
        {
            "name": name,
            "kind": "pdf" if suffix == ".pdf" else "markdown",
            "chars": len(text),
            "words": len(text.split()),
            "n_figures": len(figures),
            "notes": notes,
            "sections": [
                {
                    "title": s["title"],
                    "chars": len(s["raw"]),
                    "words": len(s["raw"].split()),
                    "subheadings": s.get("subheadings", []),
                    "raw": s["raw"],
                }
                for s in sections
            ],
        }
    )


# ── window 2: prior work ──────────────────────────────────────────────────────────

def _prior_work_payload() -> dict:
    """Every PDF in ``prior_work/``, joined with what the registry says we use it for."""
    registered = {w.pdf: w for w in registry.PRIOR_WORK}
    on_disk = sorted(p.name for p in PRIOR_WORK_DIR.glob("*.pdf")) if PRIOR_WORK_DIR.is_dir() else []

    entries = []
    for pdf in on_disk:
        work = registered.get(pdf)
        entries.append(
            {
                "pdf": pdf,
                "size_kb": round((PRIOR_WORK_DIR / pdf).stat().st_size / 1024),
                "index": work.index if work else None,
                "citation": work.citation if work else None,
                "uses": [
                    {
                        "number": use.info.number,
                        "title": use.info.title,
                        "question": use.info.question,
                        "use_case": use.info.use_case.value,
                        "status": use.status.value,
                        "summary": use.summary,
                        "package": use.package,
                        "arms": list(use.arms),
                        "reason": use.reason,
                    }
                    for slot in registry.SLOT_ORDER
                    if work and (use := work.use(slot))
                ],
            }
        )

    # Declared in the registry but the PDF is gone — worth surfacing, not hiding.
    missing = [w.pdf for w in registry.PRIOR_WORK if w.pdf not in set(on_disk)]
    return {"entries": entries, "missing": missing, "problems": registry.check()}


@app.get("/api/prior-work")
def list_prior_work() -> dict:
    return _prior_work_payload()


@app.post("/api/prior-work")
async def upload_prior_work(file: UploadFile = File(...)) -> JSONResponse:
    """Drop a prior-work PDF into ``prior_work/``. Never overwrites an existing one."""
    raw = await file.read()
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "Prior work must be a PDF.")
    if not raw:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")

    target = PRIOR_WORK_DIR / name
    if target.exists():
        raise HTTPException(
            409, f"prior_work/{name} already exists — rename the upload or remove that file first."
        )

    PRIOR_WORK_DIR.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)

    hint = (
        None
        if re.fullmatch(r"p\d{2}_[a-z0-9_]+\.pdf", name)
        else "Convention is `pNN_<shortname>.pdf` (e.g. p04_something.pdf) so the registry can key on it."
    )
    return JSONResponse(
        {
            "saved": name,
            "registered": name in {w.pdf for w in registry.PRIOR_WORK},
            "naming_hint": hint,
            "next_step": (
                "Declare all four slots for this paper in experiments/registry.py "
                "(PRIOR_WORK), including the empty ones with a reason. Then create "
                "experiments/pNN_<slot>_<name>/ for the slots you fill."
            ),
            **_prior_work_payload(),
        }
    )


# ── window 3: baselines and ablations ─────────────────────────────────────────────

def _gen_packages() -> list[tuple[registry.PriorWork, registry.Use]]:
    """Every built use-case-1 package — the external baselines and the hybrid ablations.

    ``registry.eval_packages()`` deliberately covers only the measuring harnesses, so the
    systems being measured need their own pass.
    """
    return [
        (work, use)
        for slot in (registry.Slot.EXTERNAL_BASELINE, registry.Slot.HYBRID_STAGE)
        for work in registry.PRIOR_WORK
        for use in [work.use(slot)]
        if use and use.built
    ]


def _tabs() -> list[dict]:
    """Cross-experiment comparison, then the arms that produce reviews, then what measures them.

    The registry drives the order and the wording, but the *last* pass is over the directory
    itself: a package that has written results without being declared yet still gets a tab,
    flagged as undeclared rather than dropped. Running a new experiment is therefore enough
    to make it appear here.
    """
    tabs: list[dict] = [
        {
            "id": "compare",
            "label": "Comparison",
            "kind": "compare",
            "group": "overview",
            "subtitle": "Every arm and every experiment side by side, against v0 and the human ceiling.",
            "package": "compare",
        },
        {
            "id": "v0_pipeline",
            "label": "v0 · baseline",
            "kind": "generation",
            "group": "generation",
            "subtitle": "review_pipeline unmodified — what every other arm is measured against.",
            "package": "v0_pipeline",
            "arms": [registry.BASE_ARM],
        },
    ]

    for work, use in _gen_packages():
        tabs.append(
            {
                "id": use.package,
                "label": f"{work.index} · {use.info.number} {use.info.title}",
                "kind": "generation",
                "group": "generation",
                "subtitle": use.summary,
                "question": use.info.question,
                "package": use.package,
                "status": use.status.value,
                "reason": use.reason,
                "arms": list(use.arms),
            }
        )

    for work, use in registry.eval_packages():
        tabs.append(
            {
                "id": use.package,
                "label": f"{work.index} · {use.info.number} {use.info.title}",
                "kind": "evaluation",
                "group": "evaluation",
                "subtitle": use.summary,
                "question": use.info.question,
                "package": use.package,
                "status": use.status.value,
            }
        )

    declared = {t["package"] for t in tabs}
    for package in results.packages():
        if package in declared:
            continue
        tabs.append(
            {
                "id": package,
                "label": package,
                "kind": "evaluation",
                "group": "undeclared",
                "subtitle": "Results on disk with no entry in experiments/registry.py — "
                            "declare it there to give it a name, a slot and a question.",
                "package": package,
                "status": "undeclared",
            }
        )

    tabs.append(
        {
            "id": "arms",
            "label": "All arms",
            "kind": "arms",
            "group": "overview",
            "subtitle": "Every system producing reviews, and whether its run is on disk.",
            "package": None,
        }
    )
    return tabs


@app.get("/api/experiments")
def list_experiments() -> dict:
    return {
        "tabs": _tabs(),
        "matrix": registry.matrix(),
        "problems": registry.check(),
        "version": results.data_version(),
    }


@app.get("/api/experiments/{package}")
def experiment_detail(package: str) -> dict:
    """Every run on disk for one package, plus the documents it wrote."""
    if "/" in package or ".." in package:
        raise HTTPException(400, "Bad package name.")
    package_dir = RESULTS_ROOT / package
    runs = [results.load_run(d) for d in results.run_dirs(package_dir)]
    docs = results.doc_index(package)
    if not runs and not docs["landings"] and not docs["collections"]:
        return {
            "package": package,
            "runs": [],
            "docs": docs,
            "message": f"No run yet under experiments/results/{package}/.",
        }
    return {"package": package, "runs": runs, "docs": docs}


@app.get("/api/doc")
def doc(path: str) -> dict:
    """One report, as a landing page of highlights plus its expandable sections."""
    try:
        return results.read_doc(path)
    except FileNotFoundError:
        raise HTTPException(404, f"No document at experiments/results/{path}.") from None


@app.get("/api/matrix")
def matrix() -> dict:
    """Every arm-keyed metric every experiment recorded, in one traceable table."""
    return results.compare_matrix()


@app.get("/api/vendors/{package}")
def vendors(package: str) -> dict:
    """The same arm run on different LLM vendors, joined paper by paper."""
    if "/" in package or ".." in package:
        raise HTTPException(400, "Bad package name.")
    return results.vendor_index(package)


@app.get("/api/review")
def review(path: str) -> dict:
    """One review file, rendered — for reading two vendors' reviews side by side."""
    target = (RESULTS_ROOT / path).resolve()
    if not target.is_relative_to(RESULTS_ROOT.resolve()) or not target.is_file():
        raise HTTPException(404, f"No review at experiments/results/{path}.")
    return {"path": path, "html": results.render_markdown(target.read_text(errors="replace"))}


@app.get("/api/version")
def version() -> dict:
    """A fingerprint of experiments/results/, so an open page can notice a new run."""
    return results.data_version()


@app.get("/api/arms")
def list_arms() -> dict:
    """Baselines and ablations, with whether their reviews are actually on disk."""
    arms = []
    for arm in registry.all_arms():
        reviews = arm.reviews_dir
        n_reviews = len(_reviews_by_paper(reviews)) if reviews and reviews.exists() else 0
        arms.append(
            {
                "arm_id": arm.arm_id,
                "label": arm.label,
                "origin": arm.origin,
                "slot": arm.slot.value if arm.slot else None,
                "slot_title": registry.SLOTS[arm.slot].title if arm.slot else "reference",
                "kind": arm.kind,
                "description": arm.description,
                "available": arm.available,
                "is_reference": arm.is_reference,
                "n_reviews": n_reviews,
                "reviews_dir": str(reviews.relative_to(REPO_ROOT)) if reviews else None,
            }
        )
    return {"arms": arms, "base_arm": registry.BASE_ARM}


def _stem_key(stem: str) -> tuple[int, str]:
    """Paper ids are numeric strings — sort them as numbers, not as text."""
    return (int(stem), "") if stem.isdigit() else (10**9, stem)


def _reviews_by_paper(reviews_dir: Path) -> list[dict]:
    """One entry per *paper*, not per file.

    The structured arms write ``<stem>.md`` and ``<stem>.json`` side by side — the prose and
    the machine-readable form of the same review. Counting files would double every arm's
    output, so they are grouped and offered as two formats of one review.
    """
    papers: dict[str, dict] = {}
    for path in reviews_dir.iterdir():
        if path.suffix not in (".md", ".json"):
            continue
        entry = papers.setdefault(path.stem, {"stem": path.stem, "formats": {}, "size_kb": 0.0})
        entry["formats"][path.suffix.lstrip(".")] = path.name
        entry["size_kb"] = round(entry["size_kb"] + path.stat().st_size / 1024, 1)

    for entry in papers.values():
        entry["default"] = "md" if "md" in entry["formats"] else next(iter(entry["formats"]))
    return sorted(papers.values(), key=lambda e: _stem_key(e["stem"]))


@app.get("/api/arms/{arm_id}/reviews")
def arm_reviews(arm_id: str) -> dict:
    """The review files one arm actually produced."""
    arm = registry.arm_by_id(arm_id)
    if arm is None:
        raise HTTPException(404, f"No arm '{arm_id}'.")
    if arm.reviews_dir is None:
        return {
            "arm_id": arm_id,
            "papers": [],
            "message": "The human ceiling is reconstructed from the corpus, not stored as files.",
        }
    if not arm.reviews_dir.exists():
        return {"arm_id": arm_id, "papers": [], "message": "This run has not happened yet."}

    return {"arm_id": arm_id, "label": arm.label, "papers": _reviews_by_paper(arm.reviews_dir)}


@app.get("/api/arms/{arm_id}/reviews/{name}")
def arm_review(arm_id: str, name: str) -> dict:
    """One review, rendered — markdown as HTML, structured JSON as fields plus raw."""
    arm = registry.arm_by_id(arm_id)
    if arm is None or arm.reviews_dir is None:
        raise HTTPException(404, f"No reviews for arm '{arm_id}'.")

    target = (arm.reviews_dir / name).resolve()
    if not target.is_relative_to(arm.reviews_dir.resolve()) or not target.is_file():
        raise HTTPException(404, "No such review.")

    text = target.read_text(errors="replace")
    if target.suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {"name": name, "format": "text", "text": text}
        return {"name": name, "format": "json", "data": payload}
    return {"name": name, "format": "markdown", "html": results.render_markdown(text)}


@app.get("/api/asset")
def asset(path: str) -> FileResponse:
    """Serve a chart (or any file) from under ``experiments/results/``, and nowhere else."""
    target = (RESULTS_ROOT / path).resolve()
    if not target.is_relative_to(RESULTS_ROOT.resolve()) or not target.is_file():
        raise HTTPException(404, "No such asset.")
    return FileResponse(target)


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
