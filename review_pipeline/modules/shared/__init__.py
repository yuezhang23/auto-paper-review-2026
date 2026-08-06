"""
Shared stage implementations used by 2+ pipeline modules.

These stay decoupled here (rather than folded into any single module's package)
because more than one flowchart box depends on them:
  * ``pdf2md``        — Module 1 (markdown) and Module 4 (understanding/summaries),
                        plus the dashboard's parse window, which shares its heading
                        promotion so the two cannot disagree about what a section is
  * ``arxiv_client``  — Module 3 (literature) and Module 4 (understanding)
  * ``relevance``     — Module 3 (literature) and Module 4 (understanding)
  * ``utils``         — small helpers (call_tool_json, build_related_work_context)
                        used across nearly every module
"""
