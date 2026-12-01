FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

LABEL maintenance.revision="2026.11.29"

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY params.yaml .

COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/
COPY docs/ ./docs/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
