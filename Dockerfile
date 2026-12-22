FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY models/ models/

# docker build --target test -t crash-test . && docker run --rm crash-test
FROM base AS test
RUN pip install --no-cache-dir pytest httpx
COPY tests/ tests/
CMD ["python", "-m", "pytest", "-q"]

FROM base AS service
RUN useradd --create-home app
USER app
# Whisper "small" (~480 MB) is downloaded into the image, so the service needs no internet for audio
ENV HF_HOME=/home/app/.cache/huggingface
RUN python -c "from faster_whisper import download_model; download_model('small')"
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
