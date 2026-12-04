# Tahap 1: sumber pustaka sistem (libgomp1 untuk LightGBM tanpa perlu apt-get di jaringan terbatas)
FROM python:3.11-trixie AS libs

# Tahap 2: builder virtualenv dengan dependensi terpasang & dipangkas
FROM python:3.11-slim-trixie AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv

COPY requirements.txt /tmp/requirements.txt
# CatBoost dipasang --no-deps (+ six, pandas) agar matplotlib, plotly, graphviz, dan pillow tidak ikut terpasang (~150+ MB)
RUN grep -vi '^catboost' /tmp/requirements.txt > /tmp/req-core.txt && \
    /opt/venv/bin/pip install -r /tmp/req-core.txt && \
    /opt/venv/bin/pip install --no-deps 'catboost>=1.2.0' && \
    /opt/venv/bin/pip install six pandas && \
    /opt/venv/bin/pip uninstall -y pip setuptools wheel && \
    find /opt/venv/lib/python3.11/site-packages -type d \( -name tests -o -name test -o -name __pycache__ \) -prune -exec rm -rf {} + && \
    find /opt/venv/lib/python3.11/site-packages -type f \( -name '*.pyc' -o -name '*.pyo' -o -name '*.a' -o -name '*.h' -o -name '*.hpp' -o -name '*.pxd' -o -name '*.pyi' \) -delete

# Tahap 3: runtime image ramping
FROM python:3.11-slim-trixie

# TZ: jam "WIB" yang ditampilkan aplikasi berasal dari datetime.now()
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    TZ=Asia/Jakarta

WORKDIR /app

# libgomp1 dibutuhkan LightGBM; /opt/venv berisi seluruh dependensi Python
COPY --from=libs /usr/lib/x86_64-linux-gnu/libgomp.so.1* /usr/lib/x86_64-linux-gnu/
COPY --from=builder /opt/venv /opt/venv

# Aplikasi berjalan sebagai user biasa, bukan root
RUN useradd --system --uid 10001 --no-create-home app

# Salin direktori yang writable langsung dengan --chown agar tidak menggandakan layer
COPY . .
COPY --chown=app:app csv csv
COPY --chown=app:app outputs outputs

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/refresh-state' % os.environ.get('PORT','8000'), timeout=4)"]

# Port diatur lewat env PORT (kompatibel dengan Render); lihat gunicorn.conf.py
CMD ["gunicorn", "-c", "gunicorn.conf.py", "app:app"]
