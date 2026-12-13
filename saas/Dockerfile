# Built from the repo root (see docker-compose.yml's build.context), because saas/ imports
# paperlib, review_pipeline and novelty_rag as siblings, not as installed packages.
FROM python:3.12-slim

WORKDIR /app

COPY paperlib/requirements.txt paperlib/requirements.txt
COPY review_pipeline/requirements.txt review_pipeline/requirements.txt
COPY saas/requirements.txt saas/requirements.txt
RUN pip install --no-cache-dir \
    -r paperlib/requirements.txt \
    -r review_pipeline/requirements.txt \
    -r saas/requirements.txt

COPY paperlib/ paperlib/
COPY review_pipeline/ review_pipeline/
COPY novelty_rag/ novelty_rag/
COPY saas/ saas/
COPY .claude/ .claude/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "saas.app:app", "--host", "0.0.0.0", "--port", "8000"]
