# Serves the trained fraud model with FastAPI.
# Run train.py first so models/ exists, then:
#   docker build -t fraud-api .
#   docker run -p 8000:8000 fraud-api
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py .
COPY models/ models/

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
