# syntax=docker/dockerfile:1
FROM python:3.11-slim AS build
RUN python -m venv /venv
RUN /venv/bin/pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY docker/requirements-serving.txt /tmp/requirements.txt
RUN /venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

FROM python:3.11-slim AS ui
RUN pip install --no-cache-dir streamlit==1.69.0 requests==2.34.2 && useradd --uid 10001 --create-home app
COPY ui/app.py /app/app.py
USER app
EXPOSE 8501
CMD ["streamlit", "run", "/app/app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]

FROM python:3.11-slim AS api
RUN useradd --uid 10001 --create-home app && mkdir /data && chown app /data
COPY --from=build /venv /venv
WORKDIR /app
COPY src ./src
COPY configs ./configs
COPY scripts/package_model.py ./scripts/package_model.py
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 REQUESTS_DB=/data/requests.db HF_HUB_OFFLINE=1 GIT_PYTHON_REFRESH=quiet
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
