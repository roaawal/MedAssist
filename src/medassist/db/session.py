from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from medassist.config import get_settings
from medassist.db.models import Base


@lru_cache
def get_engine(url: str | None = None) -> Engine:
    url = url or get_settings().database_url
    if url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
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

    timestamp = "TIMESTAMP WITH TIME ZONE" if engine.dialect.name == "postgresql" else "TIMESTAMP"
    new_columns = {"patient_memories": {"outdated_at": timestamp}}
    inspector = inspect(engine)
    for table, columns in new_columns.items():
        if not inspector.has_table(table):
            continue
        present = {c["name"] for c in inspector.get_columns(table)}
        for name, sql_type in columns.items():
            if name not in present:
                with engine.begin() as conn:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))


def _add_new_enum_values(engine: Engine) -> None:
    """create_all makes new tables but never changes an existing PostgreSQL enum type; add new members here."""
    if engine.dialect.name != "postgresql":
        return
    from sqlalchemy import text

    from medassist.db.models import DocumentKind

    with engine.connect() as conn:
        existing = set(conn.execute(text(
            "SELECT e.enumlabel FROM pg_enum e JOIN pg_type t ON t.oid = e.enumtypid WHERE t.typname = 'documentkind'"
        )).scalars())
    missing = [k.name for k in DocumentKind if existing and k.name not in existing]
    if missing:  # ALTER TYPE ... ADD VALUE must run outside a transaction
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
