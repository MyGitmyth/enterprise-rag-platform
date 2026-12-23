FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
RUN python -m pip install --no-cache-dir ".[api,pdf]" && useradd -m -u 10001 rag
ENV CORPUS_DB=/tmp/enterprise-rag/corpus.sqlite3
USER rag
EXPOSE 8000
CMD ["uvicorn", "enterprise_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
