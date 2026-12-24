"""Schema migrations: numbered SQL files applied in order (docs/spec.md 7.1).

The same runner as in pg-retrieve, without extensions: this schema needs none.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import resources

import psycopg
from psycopg import sql

_FILE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")
_LOCK_PREFIX = "pg_retrieve_agent.migrate:"


class MigrationError(RuntimeError):
    """The schema cannot be brought to the state the code expects."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode()).hexdigest()


@dataclass(frozen=True)
class Status:
    applied: list[int]
    pending: list[Migration]

    @property
    def current(self) -> bool:
        return not self.pending


def shipped() -> list[Migration]:
    """The migration files shipped in the package, in order."""
    found: list[Migration] = []
    for entry in resources.files("pg_retrieve_agent.migrations").iterdir():
        m = _FILE.match(entry.name)
        if m:
            found.append(Migration(int(m.group(1)), m.group(2), entry.read_text("utf-8")))
    found.sort(key=lambda mig: mig.version)
    versions = [mig.version for mig in found]
    if len(set(versions)) != len(versions):
        raise MigrationError(f"duplicate migration numbers in {versions}")
    return found


def status(conn: psycopg.Connection, schema: str) -> Status:
    """Compare the database with the shipped files without changing anything."""
    return compare(_recorded(conn, schema), shipped())


def migrate(conn: psycopg.Connection, schema: str) -> list[Migration]:
    """Create the schema and apply pending files; returns the files applied.

    The connection must be in autocommit mode: every file gets its own transaction,
    and the advisory lock is held by the session for the whole run.
    """
    if not conn.autocommit:
        raise MigrationError("migrate needs a connection in autocommit mode")
    key = _LOCK_PREFIX + schema
    conn.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (key,))
    try:
        # inside the lock: CREATE ... IF NOT EXISTS is not safe against a concurrent run
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        _ensure_bookkeeping(conn, schema)
        result = compare(_recorded(conn, schema), shipped())
        for mig in result.pending:
            _apply(conn, schema, mig)
        return result.pending
    finally:
        conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


def _ensure_bookkeeping(conn: psycopg.Connection, schema: str) -> None:
    conn.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {}.schema_migrations ("
            " version integer PRIMARY KEY,"
            " name text NOT NULL,"
            " checksum text NOT NULL,"
            " applied_at timestamptz NOT NULL DEFAULT now())"
        ).format(sql.Identifier(schema))
    )


def _recorded(conn: psycopg.Connection, schema: str) -> dict[int, str]:
    exists = conn.execute(
        "SELECT to_regclass(format('%%I.schema_migrations', %s::text)) IS NOT NULL",
        (schema,),
    ).fetchone()
    if not exists or not exists[0]:
        return {}
    rows = conn.execute(
        sql.SQL("SELECT version, checksum FROM {}.schema_migrations").format(sql.Identifier(schema))
    ).fetchall()
    return {int(v): str(c) for v, c in rows}


def compare(recorded: dict[int, str], files: list[Migration]) -> Status:
    by_version = {mig.version: mig for mig in files}
    newer = sorted(v for v in recorded if v not in by_version)
    if newer:
        raise MigrationError(
            f"the database has migrations {newer} that this code does not know; "
            "it was migrated by a newer release"
        )
    for version, checksum in recorded.items():
        if by_version[version].checksum != checksum:
            raise MigrationError(
                f"migration {version:04d} was changed after it was applied. Before the "
                "first release, drop and recreate the schema; after it, files must "
                "never be edited"
            )
    pending = [mig for mig in files if mig.version not in recorded]
    if pending and recorded and pending[0].version < max(recorded):
        raise MigrationError(
            f"migration {pending[0].version:04d} is older than applied ones; "
            "files must be added with a higher number"
        )
    return Status(sorted(recorded), pending)


def _apply(conn: psycopg.Connection, schema: str, mig: Migration) -> None:
    with conn.transaction():
        conn.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(schema)))
        conn.execute(mig.sql.encode())
        conn.execute(
            sql.SQL(
                "INSERT INTO {}.schema_migrations (version, name, checksum) VALUES (%s, %s, %s)"
            ).format(sql.Identifier(schema)),
            (mig.version, mig.name, mig.checksum),
        )
