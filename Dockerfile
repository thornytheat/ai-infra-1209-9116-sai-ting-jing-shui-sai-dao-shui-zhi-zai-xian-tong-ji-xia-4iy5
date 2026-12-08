FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ROWING_DB_PATH=/app/data/rowing_lane_rank.sqlite3

COPY pyproject.toml ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "rowing_lane_rank.server", "--host", "0.0.0.0", "--port", "8000"]
