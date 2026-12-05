# MedAssist – one image for the Streamlit app and the knowledge-base refresh job.
#
#   docker build -t medassist .
#
#   The app → http://localhost:8501 (Postgres from docker-compose; inside a container "localhost" is the
#   container itself, so the database URL points at host.docker.internal):
#   docker run --rm -v "${PWD}\.env:/app/.env:ro" -e DATABASE_URL=postgresql+psycopg://medassist:medassist@host.docker.internal:55432/medassist -p 8501:8501 --name medassist medassist
#
#   With Azure SQL, the database settings (AZURE_SQL_*) come from .env, so no -e DATABASE_URL is needed:
#   docker run --rm -v "${PWD}\.env:/app/.env:ro" -p 8501:8501 --name medassist medassist
#
#   The refresh job (same image):
#   docker run --rm -v "${PWD}\.env:/app/.env:ro" -e DATABASE_URL=postgresql+psycopg://medassist:medassist@host.docker.internal:55432/medassist medassist python scripts/kb_refresh.py
#
# No secrets are baked in. Locally the .env file is shared read-only (-v) so the app reads it exactly as it does
# outside Docker; --env-file is not used because it keeps quotes and trailing comments as part of a value
# (a quoted key then fails with 401). On Azure the same settings come from app settings / Key Vault references.

# Pinned to Debian 12 (bookworm): the Microsoft ODBC driver below is installed from Microsoft's Debian 12 repository.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Tesseract is the local OCR fallback for uploads when Document Intelligence is not set (English + Arabic).
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-ara \
    && rm -rf /var/lib/apt/lists/*

# Microsoft ODBC Driver 18 for SQL Server, used for Azure SQL Database (pyodbc). ACCEPT_EULA=Y accepts the
# driver's Microsoft licence terms: https://aka.ms/odbc18eula
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL -o /tmp/packages-microsoft-prod.deb https://packages.microsoft.com/config/debian/12/packages-microsoft-prod.deb \
    && dpkg -i /tmp/packages-microsoft-prod.deb && rm /tmp/packages-microsoft-prod.deb \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 unixodbc \
    && apt-get purge -y curl && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

# App code and the small data files it reads at run time (glossary, colloquial terms, source registry).
COPY .streamlit ./.streamlit
COPY app.py pyproject.toml ./
COPY pages ./pages
COPY src ./src
COPY scripts ./scripts
COPY data/glossary.json data/colloquial_terms.json data/egypt_brands.json ./data/
COPY data/sources ./data/sources
COPY data/knowledge ./data/knowledge

# Run as a normal user; the folders the app writes to (local SQLite, uploads, Chroma) belong to it.
RUN useradd --create-home --uid 1000 medassist \
    && mkdir -p /app/.uploads /app/.chroma \
    && chown -R medassist:medassist /app
USER medassist

ENV PYTHONPATH=/app/src

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
