"""This feature's chatbot tool: registered at import time (see saas/toolrag/registry.py's
lazy loader), handler calls straight into service.py — never back through /api/presubmission."""
from __future__ import annotations

import anyio

from saas.db.models import Paper, User
from saas.db.session import session_scope
from saas.papers import load_markdown
from saas.presubmission import service
from saas.toolrag.registry import ToolSpec, register
from saas.vendor import vendor_for


async def _handle_check_paper(user: User, payload: dict) -> dict:
    def _run() -> dict:
        db = session_scope()
        try:
            paper = db.get(Paper, payload.get("paper_id"))
            if paper is None or paper.user_id != user.id:
                return {"error": "paper not found"}
            vendor = vendor_for(user.preferred_vendor, "score")
            markdown = load_markdown(paper.content_hash)
            return service.run_presubmission_check(markdown, vendor, user_id=user.id, paper_id=paper.id)
        finally:
            db.close()

    return await anyio.to_thread.run_sync(_run)


register(ToolSpec(
    name="run_presubmission_check",
    description=(
        "Run the five-check pre-submission triage (unclear contribution, weak method "
        "description, disconnected results, overstated conclusions, poor readability) on one "
        "of the user's papers, before they commit to a full review."
    ),
    input_schema={
        "type": "object",
        "required": ["paper_id"],
        "properties": {"paper_id": {"type": "string", "description": "The paper's id."}},
    },
    handler=_handle_check_paper,
))
