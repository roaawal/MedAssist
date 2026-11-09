import os
import tempfile
from pathlib import Path

# Point the app at a throwaway SQLite DB before any medassist module reads settings.
_dir = Path(tempfile.mkdtemp())
os.environ["DATABASE_URL"] = f"sqlite:///{(_dir / 'test.db').as_posix()}"
os.environ["LOCAL_UPLOAD_DIR"] = str(_dir / "uploads")
os.environ["STORAGE_BACKEND"] = "local"
os.environ["KB_AUTO_APPROVE_PUBLIC_DOMAIN"] = "true"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""
# Tests never touch real Azure services, even when .env holds real keys (env vars beat .env).
os.environ["VECTOR_BACKEND"] = "chroma"
os.environ["AZURE_DOCINTEL_ENDPOINT"] = ""
os.environ["APPLICATIONINSIGHTS_CONNECTION_STRING"] = ""
os.environ["AZURE_OPENAI_ENDPOINT"] = ""
os.environ["AZURE_OPENAI_API_KEY"] = ""
