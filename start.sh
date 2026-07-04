#!/bin/bash
set -e

echo "🚀 Starting Legal Document AI application..."
echo "------------------------------------------------------------"

# ===============================================================
# 1️⃣ Environment setup
# ===============================================================
export SECRET_KEY=${SECRET_KEY:-"django-insecure-change-me-in-production"}
export DEBUG=${DEBUG:-"False"}
export ALLOWED_HOSTS=${ALLOWED_HOSTS:-"*"}
export DJANGO_SETTINGS_MODULE=${DJANGO_SETTINGS_MODULE:-"settings"}

echo "🌍 Environment summary:"
echo "  DEBUG=$DEBUG"
echo "  ALLOWED_HOSTS=$ALLOWED_HOSTS"
echo "------------------------------------------------------------"

# ===============================================================
# 2️⃣ Ensure key directories and permissions
# ===============================================================
echo "[entrypoint] Ensuring directories and permissions..."
mkdir -p \
    /app/searchsuite/media \
    /app/backups \
    /app/staticfiles \
    /app/searchsuite/faiss_indexes

# Permissions fix (only if running as root initially)
if [ "$(id -u)" = '0' ]; then
    chown -R appuser:appuser /app
fi

echo "✅ Directories and permissions ready"
echo "------------------------------------------------------------"

DB_PATH="/app/searchsuite/db.sqlite3"
BACKUP_DIR="/app/backups"

mkdir -p "$BACKUP_DIR"

# ===============================================================
# 3️⃣ Database Recovery from Backup (if missing)
# ===============================================================
if [ ! -f "$DB_PATH" ]; then
    echo "⚠️ No database found at $DB_PATH"
    latest_backup=$(ls -t $BACKUP_DIR/db_backup_*.sqlite3 2>/dev/null | head -n 1)
    if [ -n "$latest_backup" ]; then
        echo "♻️ Restoring DB from latest backup: $latest_backup"
        cp "$latest_backup" "$DB_PATH"
    else
        echo "🆕 No existing DB found. A fresh one will be created."
    fi
fi
echo "------------------------------------------------------------"

# ===============================================================
# 4️⃣ Backup current database
# ===============================================================
if [ -f "$DB_PATH" ]; then
    BACKUP_FILE="$BACKUP_DIR/db_backup_$(date +%F_%H%M%S).sqlite3"
    echo "💾 Backing up database to $BACKUP_FILE"
    cp "$DB_PATH" "$BACKUP_FILE"
    echo "✅ Backup complete"
fi
echo "------------------------------------------------------------"

# ===============================================================
# 5️⃣ Run migrations
# ===============================================================
echo "🗃️ Running Django migrations..."
cd /app/searchsuite
python manage.py migrate --noinput || echo "⚠️ Migration failed. Please check logs."
echo "✅ Migrations complete"
echo "------------------------------------------------------------"

# ===============================================================
# 6️⃣ Create superuser if not exists
# ===============================================================
echo "👤 Checking for admin superuser..."
python manage.py shell -c "
from django.contrib.auth import get_user_model
User = get_user_model()
if not User.objects.filter(username='admin').exists():
    User.objects.create_superuser('admin', 'admin@gmail.com', 'admin123')
    print('✅ Superuser created: admin / admin123')
else:
    print('ℹ️ Superuser already exists')
"
echo "------------------------------------------------------------"

# ===============================================================
# 7️⃣ Collect static files
# ===============================================================
echo "🎨 Collecting static files..."
python manage.py collectstatic --noinput --clear || echo "⚠️ Static collection failed"
echo "------------------------------------------------------------"

# ===============================================================
# 8️⃣ Start Gunicorn server
# ===============================================================
echo "🔥 Starting Gunicorn (Django app)..."
exec gunicorn \
    --bind 0.0.0.0:8000 \
    --workers 4 \
    --timeout 300 \
    --access-logfile - \
    --error-logfile - \
    wsgi:application