"""
Shared test setup.

Unit tests need nothing. The database tests need a running Postgres; they use a
SEPARATE database (default: fin_data_test) so your real fin_data is never touched,
and are skipped automatically if Postgres can't be reached.

Override the test database name with TEST_DB_NAME; host/user/port/password come
from the usual DB_* environment variables.
"""
import os

# Must happen before merton_dd.config is imported anywhere.
os.environ["DB_NAME"] = os.environ.get("TEST_DB_NAME", "fin_data_test")

import psycopg2  # noqa: E402
import pytest  # noqa: E402

from merton_dd import config  # noqa: E402
from merton_dd.data.sec_tags import TAG_MAP  # noqa: E402
from merton_dd.db.connection import connect  # noqa: E402

STATEMENT_TABLES = {"income": "income_statement", "balance": "balance_sheet", "cashflow": "cashflow_statement"}


def _create_database_if_missing():
    try:
        connect().close()
        return
    except psycopg2.OperationalError as e:
        if "does not exist" not in str(e):
            raise
    admin = psycopg2.connect(dbname="postgres", user=config.DB_USER, password=config.DB_PASSWORD,
                             host=config.DB_HOST, port=config.DB_PORT)
    admin.autocommit = True
    admin.cursor().execute(f'CREATE DATABASE "{config.DB_NAME}"')
    admin.close()


def _create_schema():
    """Tables matching what the code reads and writes."""
    conn = connect()
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS calc, income_statement, balance_sheet, cashflow_statement, debt_structure")
    with open(os.path.join(os.path.dirname(__file__), "..", "db", "schema.sql")) as f:
        schema = f.read()
    cur.execute(schema[schema.index("create table if not exists debt_structure"):])   # same DDL as production
    for kind, table in STATEMENT_TABLES.items():
        cols = ", ".join(f"{c} NUMERIC" for c in TAG_MAP[kind])
        cur.execute(f"CREATE TABLE {table} (id SERIAL PRIMARY KEY, statement_date DATE UNIQUE, {cols})")
    cur.execute("""
        CREATE TABLE calc (
            -- Same column types as db/schema.sql: BIGINT columns matter, because
            -- dividing two BIGINTs in SQL is integer division.
            statement_date DATE PRIMARY KEY, filing_date DATE NOT NULL,
            volatility NUMERIC(10, 9), share_price DECIMAL(10, 4), riskfreerate NUMERIC(10, 6),
            default_point BIGINT, market_cap BIGINT, market_val_assets BIGINT,
            asset_vol NUMERIC(10, 9), distance_to_default DECIMAL(10, 4), dtd_value DECIMAL(10, 4),
            bc_market_val_assets BIGINT, bc_asset_vol NUMERIC(10, 9),
            bc_distance_to_default DECIMAL(10, 4), bc_default_prob DECIMAL(10, 4),
            mc_default_prob_1y DECIMAL(10, 4), mc_default_prob_2y DECIMAL(10, 4),
            mc_default_prob_3y DECIMAL(10, 4), mc_default_prob_4y DECIMAL(10, 4),
            mc_default_prob_5y DECIMAL(10, 4), mc_distance_to_default DECIMAL(10, 4),
            mc_barrier TEXT,
            FOREIGN KEY (filing_date) REFERENCES income_statement (statement_date),
            FOREIGN KEY (filing_date) REFERENCES balance_sheet (statement_date),
            FOREIGN KEY (filing_date) REFERENCES cashflow_statement (statement_date)
        )
    """)
    conn.commit()
    conn.close()


@pytest.fixture
def test_db():
    """A fresh, empty test database. Skips the test if Postgres isn't available."""
    if config.DB_NAME == "fin_data":
        pytest.fail("Refusing to run database tests against the real fin_data database.")
    try:
        _create_database_if_missing()
    except psycopg2.OperationalError as e:
        pytest.skip(f"Postgres not available: {e}")
    _create_schema()
    yield
