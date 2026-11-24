from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator
import struct

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from medassist.config import get_settings
from medassist.db.models import Base


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    settings = get_settings()
    url = url or settings.database_url
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False})
    elif url.startswith("mssql+pyodbc"):
        engine = create_engine(url, pool_pre_ping=True, pool_recycle=1800, connect_args={"timeout": 15})
    else:
        engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 10})

    # Azure SQL authentication through Microsoft Entra ID. The SQLAlchemy URL must
    # use mssql+pyodbc and must not contain SQL username/password when this is enabled.
    if url.startswith("mssql+pyodbc") and settings.azure_sql_use_entra_id:
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential(
            managed_identity_client_id=settings.azure_sql_client_id or None
        )
        token_struct_key = 1256  # SQL_COPT_SS_ACCESS_TOKEN

        @event.listens_for(engine, "do_connect")
        def provide_azure_sql_token(dialect, conn_rec, cargs, cparams):
            token = credential.get_token("https://database.windows.net/.default").token.encode("utf-16-le")
            token_bytes = struct.pack("<I", len(token)) + token
            attrs = dict(cparams.get("attrs_before") or {})
            attrs[token_struct_key] = token_bytes
            cparams["attrs_before"] = attrs
            # SQLAlchemy's pyodbc dialect adds Trusted_Connection=Yes when the URL
            # has no username/password. ODBC token authentication forbids that flag.
            if cargs and isinstance(cargs[0], str):
                cargs[0] = cargs[0].replace(";Trusted_Connection=Yes", "")

    return engine


def init_db(engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    _add_new_enum_values(engine)


def _add_new_enum_values(engine: Engine) -> None:
    """PostgreSQL-only compatibility for enum additions in existing installations."""
    if engine.dialect.name != "postgresql":
        return
    from sqlalchemy import text
    from medassist.db.models import DocumentKind
    with engine.connect() as conn:
        existing = set(conn.execute(text(
            "SELECT e.enumlabel FROM pg_enum e JOIN pg_type t ON t.oid = e.enumtypid WHERE t.typname = 'documentkind'"
        )).scalars())
    missing = [k.name for k in DocumentKind if existing and k.name not in existing]
    if missing:
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            for name in missing:
                conn.execute(text(f"ALTER TYPE documentkind ADD VALUE IF NOT EXISTS '{name}'"))


@lru_cache
def _factory(url: str | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    session = _factory(url)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
