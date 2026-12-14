# Website + API in a container.
#   docker build -t csv-cleaning-agent .
#   docker run -p 8000:8000 -e CSV_CLEAN_TOKEN=change-me csv-cleaning-agent
# For the LLM planner, build with: --build-arg EXTRAS=web,openai  and pass -e OPENAI_API_KEY=...
FROM python:3.12-slim

ARG EXTRAS=web
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    CSV_CLEAN_DATA_DIR=/data
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY csv_cleaning_agent ./csv_cleaning_agent
RUN pip install --no-cache-dir ".[${EXTRAS}]" \
 && useradd --create-home cleaner && mkdir -p /data && chown cleaner /data
USER cleaner
EXPOSE 8000
CMD ["csv-clean", "web", "--host", "0.0.0.0", "--port", "8000"]
