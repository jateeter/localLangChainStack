FROM python:3.15-slim AS wheels

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt check_deps.py ./
# The resolved tree must pass the dependency and licence check (#2); its
# licence inventory ships in the image for the release bill of materials.
RUN --mount=type=bind,from=wheels,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links /wheels -r requirements.txt \
    && mkdir -p /app/bom && python check_deps.py --bom /app/bom/python-licences.json \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /data && chown app:app /data
COPY app.py behaviors.py derive.py assistants.py capability.py aauth_resource.py aauth_signing.py jcs.py tools.py mcp_acs.py ifrs_workflow.py lane_tls.py serve.py healthcheck.py ./
USER app
# Tasks, LangGraph checkpoints and the dispatch index (RE_LANGSTACK_STATE_DIR).
VOLUME ["/data"]
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD ["python", "healthcheck.py", "8090"]
CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "8090"]
