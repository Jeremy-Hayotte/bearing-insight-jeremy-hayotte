FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 APP_HOST=0.0.0.0 APP_PORT=10000 MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /app

RUN addgroup --system app && adduser --system --ingroup app app
COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt
COPY --chown=app:app . .
USER app

EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import os, urllib.request; port=os.environ.get('PORT') or os.environ.get('APP_PORT', '10000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"
CMD ["sh", "-c", "waitress-serve --host=0.0.0.0 --port=${PORT:-${APP_PORT:-10000}} wsgi:app"]
