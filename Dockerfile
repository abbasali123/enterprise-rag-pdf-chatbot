FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY data/sample ./data/sample
COPY data/eval ./data/eval
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data/chroma && chown -R app /app
USER app

EXPOSE 8501 8000
# Default: Streamlit UI. The API image command is overridden in docker-compose.
CMD ["streamlit", "run", "src/rag_chatbot/ui/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
