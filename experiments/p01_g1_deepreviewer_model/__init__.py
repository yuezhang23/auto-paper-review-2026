"""**p01 · use case 1.1 (external baseline)** — DeepReviewer run as an arm of its own, on Colab.

Prior work: Weng et al., *DeepReviewer 2.0* — ``prior_work/p01_deepreviewer2.pdf``. The 7B/14B
weights from that line (``WestlakeNLP/DeepReviewer-*``) are the strongest openly available
automated reviewers, so they answer the question our other experiments cannot: is our
pipeline's coverage good *for an automated system*, or only good relative to itself?

**Licensing.** DeepReviewer and CycleReviewer weights carry custom licenses that forbid use
for official peer review in any capacity. They are used here purely as an offline research
baseline on ICLR submissions whose decisions are already public; no output is submitted to a
venue or shown to an author. Both Hugging Face repos are gated — the license must be
accepted before the weights download.

**Division of labour.** The notebook does GPU work only: tokens in, generations out,
written durably to Drive. It does **not** map to our review shape or score dimensions. That
mapping is local, free, and something we will want to iterate on; putting it in the notebook
would mean burning a GPU session for every tweak.

No Colab or Google credentials are available in this environment, so the notebook cannot be
executed from here. ``build_notebook.py`` generates it, ``notebook/README.md`` says exactly
what the human must do, and ``contract.py`` defines the artifact they bring back. A 2-paper
fixture (``testdata/fixture_run.json``) proves the whole local path — ingest, adapt,
coverage, render — with no GPU, before anyone opens Colab.
"""

EXPERIMENT = "p01_g1_deepreviewer_model"

__all__ = ["EXPERIMENT"]
