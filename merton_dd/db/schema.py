"""Creates the database and its tables, or brings an older one up to date.

Runs on every app start. db/schema.sql is written to be repeatable (everything
is "if not exists"), so on an up-to-date database this changes nothing.
"""
from pathlib import Path

import psycopg2
from psycopg2 import sql

from merton_dd import config
from merton_dd.db.connection import connect

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "db" / "schema.sql"


def _create_database_if_missing() -> None:
    """Docker's postgres image creates DB_NAME itself; a local Postgres may not have it."""
    try:
        connect().close()
        return
    except psycopg2.OperationalError as e:
        if "does not exist" not in str(e):
            raise
    admin = psycopg2.connect(dbname="postgres", user=config.DB_USER, password=config.DB_PASSWORD,
                             host=config.DB_HOST, port=config.DB_PORT)
    admin.autocommit = True   # CREATE DATABASE can't run inside a transaction
    try:
        admin.cursor().execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(config.DB_NAME)))
    finally:
        admin.close()
    print(f"Created database {config.DB_NAME}.")


def ensure_schema() -> None:
    """Raises if the database can't be reached or the schema can't be applied."""
    _create_database_if_missing()
    conn = connect()
    try:
        with conn, conn.cursor() as cur:   # one transaction: all of it applies, or none
            cur.execute(SCHEMA_FILE.read_text())
    finally:
        conn.close()
