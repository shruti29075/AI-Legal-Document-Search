# =====================================================================
# 🐍 Use Python 3.10 slim image for better performance
# =====================================================================
FROM python:3.10-slim

# =====================================================================
# 🌱 Environment Variables
# =====================================================================
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    APP_USER=appuser \
    APP_HOME=/home/appuser \
    WORKDIR=/app \
    SQLITE_DB_PATH=/app/searchsuite/db.sqlite3

# =====================================================================
# 📂 Working Directory
# =====================================================================
WORKDIR ${WORKDIR}

# =====================================================================
# 🧰 System Dependencies
# =====================================================================
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-mar \
        poppler-utils \
        libpq-dev \
        gcc \
        g++ \
        curl \
        sqlite3 \
        bash \
        build-essential && \
    rm -rf /var/lib/apt/lists/*

# =====================================================================
# 📦 Python Dependencies
# =====================================================================
COPY searchsuite/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# =====================================================================
# 🧾 Application Code
# =====================================================================
COPY . .

# Make start script executable
RUN chmod +x ./start.sh

# Create static and media directories
RUN mkdir -p /app/staticfiles /app/media

# =====================================================================
# 👤 Create Non-Root App User
# =====================================================================
RUN adduser --disabled-password --gecos '' ${APP_USER} && \
    chown -R ${APP_USER}:${APP_USER} ${WORKDIR}

# =====================================================================
# 🌐 Networking & Health Check
# =====================================================================
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -fsS http://localhost:8000/ || exit 1

# =====================================================================
# 🎯 Entrypoint
# =====================================================================
ENTRYPOINT ["./start.sh"]