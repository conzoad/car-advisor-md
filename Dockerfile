FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# libgomp — OpenMP-библиотека, нужна LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-lock.txt ./
RUN pip install -r requirements-lock.txt

COPY . .
RUN pip install --no-deps -e .

EXPOSE 8000 8501 5000
CMD ["uvicorn", "car_advisor.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
