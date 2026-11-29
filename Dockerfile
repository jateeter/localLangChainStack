FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt check_deps.py ./
# The resolved tree must pass the dependency and licence check (#2); its
# licence inventory ships in the image for the release bill of materials.
RUN pip install --no-cache-dir -r requirements.txt \
    && mkdir -p /app/bom && python check_deps.py --bom /app/bom/python-licences.json \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /data && chown app:app /data
COPY app.py behaviors.py ./
USER app
# Tasks, LangGraph checkpoints and the dispatch index (RE_LANGSTACK_STATE_DIR).
VOLUME ["/data"]
EXPOSE 8090
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8090"]
