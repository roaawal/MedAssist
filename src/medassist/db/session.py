from __future__ import annotations

import re
from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from medassist.config import get_settings
from medassist.db.models import Base


def odbc_driver() -> str:
    """The SQL Server ODBC driver to use: the setting, else the newest one installed (18 in the Docker image)."""
    configured = get_settings().azure_sql_odbc_driver
    if configured:
        return configured
    import pyodbc

    found = sorted(
        (int(m.group(1)), name)
        for name in pyodbc.drivers()
        if (m := re.fullmatch(r"ODBC Driver (\d+) for SQL Server", name))
    )
    if not found:
        raise RuntimeError(
            "No 'ODBC Driver NN for SQL Server' is installed. Install Microsoft ODBC Driver 18 for SQL Server "
            "or set AZURE_SQL_ODBC_DRIVER."
        )
    return found[-1][1]


def database_url() -> str | URL:
    """Azure SQL when AZURE_SQL_SERVER is set, otherwise DATABASE_URL (Postgres or SQLite)."""
    s = get_settings()
    if not s.azure_sql_server:
        return s.database_url
    missing = [n for n, v in {"AZURE_SQL_DATABASE": s.azure_sql_database, "AZURE_SQL_USER": s.azure_sql_user,
                              "AZURE_SQL_PASSWORD": s.azure_sql_password}.items() if not v]
    if missing:
        raise RuntimeError(f"AZURE_SQL_SERVER is set but {', '.join(missing)} is empty.")
    # URL.create escapes the password, so special characters need no manual encoding.
    return URL.create(
        "mssql+pyodbc",
        username=s.azure_sql_user,
        password=s.azure_sql_password,
        host=s.azure_sql_server,
        port=1433,
        database=s.azure_sql_database,
        query={"driver": odbc_driver(), "Encrypt": "yes", "TrustServerCertificate": "no"},
    )


@lru_cache
def get_engine(url: str | URL | None = None) -> Engine:
    url = url or database_url()
    backend = make_url(url).get_backend_name()
    if backend == "sqlite":
        kwargs = {"connect_args": {"check_same_thread": False}}
    elif backend == "mssql":
        # Azure SQL drops idle connections after about 30 minutes, so recycle before that. The login timeout is
        # generous because a serverless database that has paused takes a while to resume.
        # deprecate_large_types: long text is NVARCHAR(max), never the deprecated NTEXT.
        kwargs = {"pool_pre_ping": True, "pool_recycle": 1800, "connect_args": {"timeout": 30},
                  "deprecate_large_types": True}
    else:
        # Fail fast instead of hanging the page when the database host is unreachable.
        kwargs = {"pool_pre_ping": True, "connect_args": {"connect_timeout": 10}}
    return create_engine(url, **kwargs)


def init_db(engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    _add_new_enum_values(engine)
    _add_new_columns(engine)


def _add_new_columns(engine: Engine) -> None:
    """create_all never adds a column to an existing table; add new nullable columns here."""
    from sqlalchemy import inspect, text

    dialect = engine.dialect.name
    # On SQL Server TIMESTAMP is a row version number, not a date: use DATETIMEOFFSET there.
    timestamp = {"postgresql": "TIMESTAMP WITH TIME ZONE", "mssql": "DATETIMEOFFSET"}.get(dialect, "TIMESTAMP")
    add = "ADD" if dialect == "mssql" else "ADD COLUMN"  # T-SQL has no COLUMN keyword here
    new_columns = {"patient_memories": {"outdated_at": timestamp}}
    inspector = inspect(engine)
    for table, columns in new_columns.items():
        if not inspector.has_table(table):
            continue
        present = {c["name"] for c in inspector.get_columns(table)}
        for name, sql_type in columns.items():
            if name not in present:
                with engine.begin() as conn:
                    conn.execute(text(f"ALTER TABLE {table} {add} {name} {sql_type} NULL"))


def _add_new_enum_values(engine: Engine) -> None:
    """create_all makes new tables but never changes an existing PostgreSQL enum type; add new members here."""
    if engine.dialect.name != "postgresql":
        return
    from sqlalchemy import text

    from medassist.db.models import ChatType, DocumentKind

    for type_name, members in (("documentkind", DocumentKind), ("chattype", ChatType)):
        with engine.connect() as conn:
            existing = set(conn.execute(text(
                "SELECT e.enumlabel FROM pg_enum e JOIN pg_type t ON t.oid = e.enumtypid WHERE t.typname = :t"
            ), {"t": type_name}).scalars())
        missing = [k.name for k in members if existing and k.name not in existing]
        if missing:  # ALTER TYPE ... ADD VALUE must run outside a transaction
            with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                for name in missing:
                    conn.execute(text(f"ALTER TYPE {type_name} ADD VALUE IF NOT EXISTS '{name}'"))


@lru_cache
def _factory(url: str | URL | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


@contextmanager
def session_scope(url: str | URL | None = None) -> Iterator[Session]:
    session = _factory(url)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
