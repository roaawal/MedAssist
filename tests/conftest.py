import os
import tempfile
from pathlib import Path

# Point the app at a throwaway SQLite DB before any medassist module reads settings.
_dir = Path(tempfile.mkdtemp())
os.environ["DATABASE_URL"] = f"sqlite:///{(_dir / 'test.db').as_posix()}"
os.environ["AZURE_SQL_SERVER"] = ""  # never the Azure SQL database, even when .env points at it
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
# The claim check adds a model call after every answer; graph tests that script the model's replies turn it on
# themselves (tests/test_verify.py).
os.environ["CLAIM_CHECK_ENABLED"] = "false"
# Memory updates run in the same thread in tests, so a test can read them right after run_chat (test_memory.py
# covers the background worker).
os.environ["MEMORY_IN_BACKGROUND"] = "false"
