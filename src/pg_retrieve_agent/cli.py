"""Command line: run the service, or migrate its database schema."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pg_retrieve_agent import __version__
from pg_retrieve_agent.config import ConfigError, load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pg-retrieve-agent", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="run the service")
    mig = commands.add_parser("migrate", help="create or update the database schema")
    mig.add_argument("--check", action="store_true", help="only report pending migrations")
    args = parser.parse_args(argv)
    try:
        return _serve() if args.command == "serve" else _migrate(check=args.check)
    except ConfigError as exc:
        print(f"pg-retrieve-agent: {exc}", file=sys.stderr)
        return 2


def _serve() -> int:
    import uvicorn

    from pg_retrieve_agent.app import create_app

    config = load_config()
    uvicorn.run(
        create_app(config),
        host=config.server.host,
        port=config.server.port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=10,
    )
    return 0


def _migrate(*, check: bool) -> int:
    import psycopg

    from pg_retrieve_agent import migrate

    schema = load_config().database.schema_
    try:
        with psycopg.connect("", autocommit=True) as conn:
            if check:
                pending = migrate.status(conn, schema).pending
                print("\n".join(f"pending: {m.version:04d} {m.name}" for m in pending) or "current")
                return 1 if pending else 0
            applied = migrate.migrate(conn, schema)
    except (psycopg.Error, migrate.MigrationError) as exc:
        print(f"pg-retrieve-agent: {exc}", file=sys.stderr)
        return 1
    print("\n".join(f"applied: {m.version:04d} {m.name}" for m in applied) or "nothing to do")
    return 0
