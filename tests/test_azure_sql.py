"""Azure SQL Database: connection settings and the SQL Server form of every table (no server needed)."""
import pytest
from sqlalchemy.dialects import mssql
from sqlalchemy.schema import CreateTable

from medassist.config import get_settings
from medassist.db import session as db_session
from medassist.db.models import Base


@pytest.fixture
def azure_sql(monkeypatch):
    s = get_settings()
    for k, v in {"azure_sql_server": "demo.database.windows.net", "azure_sql_database": "medassist",
                 "azure_sql_user": "medassist_app", "azure_sql_password": "p@ss:w/rd#1",
                 "azure_sql_odbc_driver": "ODBC Driver 18 for SQL Server"}.items():
        monkeypatch.setattr(s, k, v)
    return s


def test_tests_never_use_azure_sql():
    assert not get_settings().azure_sql_server
    assert str(db_session.database_url()).startswith("sqlite")


def test_azure_sql_url(azure_sql):
    url = db_session.database_url()
    assert url.drivername == "mssql+pyodbc"
    assert (url.host, url.port, url.database, url.username) == ("demo.database.windows.net", 1433, "medassist",
                                                                "medassist_app")
    assert url.password == "p@ss:w/rd#1"  # special characters kept exactly, escaped only in the rendered URL
    assert url.query == {"driver": "ODBC Driver 18 for SQL Server", "Encrypt": "yes", "TrustServerCertificate": "no"}
    assert "p@ss" not in repr(url)        # the password is hidden when the URL is printed or logged


def test_azure_sql_missing_setting(azure_sql, monkeypatch):
    monkeypatch.setattr(azure_sql, "azure_sql_password", "")
    with pytest.raises(RuntimeError, match="AZURE_SQL_PASSWORD"):
        db_session.database_url()


def test_odbc_driver_picks_newest(azure_sql, monkeypatch):
    import pyodbc

    monkeypatch.setattr(azure_sql, "azure_sql_odbc_driver", "")
    monkeypatch.setattr(pyodbc, "drivers", lambda: ["SQL Server", "ODBC Driver 17 for SQL Server",
                                                    "ODBC Driver 18 for SQL Server"])
    assert db_session.odbc_driver() == "ODBC Driver 18 for SQL Server"
    monkeypatch.setattr(pyodbc, "drivers", lambda: ["SQL Server"])
    with pytest.raises(RuntimeError, match="ODBC Driver"):
        db_session.odbc_driver()


def _ddl(dialect) -> dict[str, str]:
    return {t.name: str(CreateTable(t).compile(dialect=dialect)) for t in Base.metadata.sorted_tables}


@pytest.fixture
def mssql_dialect(azure_sql):
    """The dialect of the engine the app would build for Azure SQL (creating it does not connect)."""
    engine = db_session.get_engine(db_session.database_url())
    assert isinstance(engine.dialect, mssql.dialect)
    return engine.dialect


def test_every_table_compiles_for_sql_server(mssql_dialect):
    ddl = _ddl(mssql_dialect)
    assert {"users", "patients", "messages", "kb_documents"} <= set(ddl)
    assert not any("NTEXT" in sql for sql in ddl.values())  # deprecated type: NVARCHAR(max) instead


def test_text_is_unicode_on_sql_server(mssql_dialect):
    """Arabic must survive: text columns are NVARCHAR, not VARCHAR (which would turn it into '???')."""
    ddl = _ddl(mssql_dialect)
    assert "content NVARCHAR(max)" in ddl["messages"]
    assert "full_name NVARCHAR(255)" in ddl["users"]
    assert "fact NVARCHAR(max)" in ddl["patient_memories"]
    assert "citations NVARCHAR(max)" in ddl["messages"]                    # JSON
    assert "created_at DATETIMEOFFSET" in ddl["messages"]                   # time zone kept
    assert "url VARCHAR(1024)" in ddl["kb_documents"]                       # indexed: stays under the 1700-byte key limit
