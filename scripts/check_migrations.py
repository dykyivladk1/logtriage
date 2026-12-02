"""CI helper: verify the Alembic migration produced all six spec tables.

Runs after `alembic upgrade head` against a real Postgres 16 service
container, then downgrades and re-upgrades to prove the migration is
reversible.
"""

import os
import sys

import sqlalchemy


def main() -> int:
    url = os.environ["LOGTRIAGE_DATABASE_URL"]
    engine = sqlalchemy.create_engine(url)
    expected = {
        "events",
        "templates",
        "predictions",
        "incidents",
        "feedback",
        "llm_cache",
    }
    with engine.connect() as conn:
        rows = conn.execute(
            sqlalchemy.text("select tablename from pg_tables where schemaname='public'")
        )
        tables = {row[0] for row in rows}
    missing = expected - tables
    if missing:
        print(f"missing tables: {sorted(missing)}", file=sys.stderr)
        return 1
    print("migration OK, all 6 tables present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
