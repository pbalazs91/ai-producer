FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MUSIC_DEPLOY_MODE=1 MUSIC_CACHE_ROOT=/data/cache
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ffmpeg libsndfile1 espeak-ng libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home --uid 10001 producer && mkdir -p /data/cache && chown -R producer:producer /data /app
USER producer
EXPOSE 7862
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7862/_stcore/health',timeout=3)"
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=7862","--server.headless=true","--browser.gatherUsageStats=false"]
