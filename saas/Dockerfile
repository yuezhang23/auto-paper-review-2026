# Built from the repo root (see docker-compose.yml's build.context). ``paperlib/`` is a
# top-level package (sibling of research/ and saas/, since both reference it) imported as
# `paperlib.X` — resolves straight off /app, no PYTHONPATH entry needed for it. `novelty_rag`
# lives under research/ and is imported unqualified too (`novelty_rag.X`), so research/ needs
# its own PYTHONPATH entry. The review pipeline is vendored inside saas/ itself, at
# saas/review/pipeline/, and imported fully qualified (`saas.review.pipeline.X`) — it needs
# nothing beyond the repo root already being on sys.path for `saas.*` to resolve.
FROM python:3.12-slim

WORKDIR /app

COPY paperlib/requirements.txt paperlib/requirements.txt
COPY saas/review/pipeline/requirements.txt saas/review/pipeline/requirements.txt
COPY saas/requirements.txt saas/requirements.txt
RUN pip install --no-cache-dir \
    -r paperlib/requirements.txt \
    -r saas/review/pipeline/requirements.txt \
    -r saas/requirements.txt

COPY paperlib/ paperlib/
COPY research/novelty_rag/ research/novelty_rag/
COPY saas/ saas/
COPY .claude/ .claude/

ENV PYTHONUNBUFFERED=1
# /app itself resolves paperlib/ and saas/ as top-level packages; research/ is added so
# novelty_rag (unqualified `novelty_rag.X` imports) resolves the same way.
ENV PYTHONPATH=/app:/app/research
EXPOSE 8000

CMD ["uvicorn", "saas.app:app", "--host", "0.0.0.0", "--port", "8000"]
