"""Schema consistency tests that need no running database.

CI runs `alembic upgrade head` against a real Postgres 16 service container;
these tests verify locally that the ORM metadata and the initial migration
declare the same tables and that constraints enforce the documented
idempotency rules.
"""

import re
from pathlib import Path

import pytest
from sqlalchemy.schema import CreateTable

from logtriage_common.db import Base

MIGRATION = Path("migrations/versions/0001_initial_schema.py")
MIGRATION_OUTBOX = Path("migrations/versions/0002_outbox.py")
MIGRATION_SPEND = Path("migrations/versions/0003_llm_spend.py")
TABLES = {
    "events",
    "templates",
    "predictions",
    "incidents",
    "feedback",
    "llm_cache",
    "outbox",
    "llm_spend",
}


def test_metadata_contains_all_spec_tables() -> None:
    assert set(Base.metadata.tables) == TABLES


@pytest.mark.parametrize("table", sorted(TABLES))
def test_migration_declares_every_table(table: str) -> None:
    for path in (MIGRATION, MIGRATION_OUTBOX, MIGRATION_SPEND):
        text = path.read_text()
        if re.search(rf'op\.create_table\(\s*"{table}"', text):
            return
    raise AssertionError(f"table {table} not created by any migration")


def test_prediction_idempotency_constraint() -> None:
    # At-least-once delivery: a replayed event must not create a second
    # prediction row for the same model version.
    ct = str(CreateTable(Base.metadata.tables["predictions"]))
    assert "uq_predictions_event_model" in ct
    assert "event_id" in ct and "model_version" in ct


def test_events_primary_key_is_event_id() -> None:
    ct = str(CreateTable(Base.metadata.tables["events"]))
    assert "PRIMARY KEY (event_id)" in ct


def test_llm_cache_keyed_by_full_cache_key() -> None:
    # ADR 0004: the cache key is a SHA-256 over template + model version +
    # params fingerprint; the plain template/model pair is NOT the primary key
    # because a template alone can mask parameters that change the label.
    ct = str(CreateTable(Base.metadata.tables["llm_cache"]))
    assert "PRIMARY KEY (cache_key)" in ct
    assert "template_id" in ct and "model_version" in ct


def test_incident_status_index_exists() -> None:
    names = {idx.name for idx in Base.metadata.tables["incidents"].indexes}
    assert "ix_incidents_status_last_seen" in names


def test_ci_validates_migrations_with_committed_script() -> None:
    # The migration check must live in scripts/check_migrations.py, not an
    # inline `python -c` block: inline quoting broke CI once already.
    wf = Path(".github/workflows/ci.yml").read_text()
    assert "python scripts/check_migrations.py" in wf
    # The only remaining inline python should be the trivial import smoke test.
    assert wf.count("python -c") == 1


def test_ci_service_container_is_job_level() -> None:
    # Regression guard: GitHub Actions only accepts `services:` at the job
    # level. Nesting it inside `steps:` made the workflow fail to parse, so
    # CI ran zero jobs (observed on 2026-12-02).
    wf = Path(".github/workflows/ci.yml").read_text()
    lines = wf.splitlines()
    job_idx = next(i for i, line in enumerate(lines) if line.strip() == "test:")
    steps_idx = next(i for i, line in enumerate(lines) if line.strip() == "steps:")
    svc_idx = next(i for i, line in enumerate(lines) if line.strip() == "services:")
    assert job_idx < svc_idx < steps_idx


def test_migration_0001_downgrade_only_drops_0001_objects() -> None:
    # Regression guard (CI failure on 2026-12-05): 0001's downgrade tried to
    # drop the outbox table/index created by 0002, breaking
    # `alembic downgrade base` after `upgrade head`. Each migration's
    # downgrade must only remove objects its own upgrade created.
    down = MIGRATION.read_text()
    up = MIGRATION_OUTBOX.read_text()
    assert "outbox" not in down.split("def downgrade")[1]
    assert 'op.drop_table("outbox")' in up.split("def downgrade")[1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
