"""Re-key llm_cache to the full cache key (template + model_version + params).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-11

The spec's llm_cache PK is (template_id, model_version), but a template alone
masks parameters that can change the verdict (see ml/cache_budget.py), so the
cache is keyed by the SHA-256 cache_key over template + model version +
canonical params. The table is cache-only state; recreating it is safe (worst
case: more LLM calls until it refills).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_table("llm_cache")
    op.create_table(
        "llm_cache",
        sa.Column("cache_key", sa.String(64), primary_key=True),
        sa.Column("template_id", sa.String(64), nullable=False),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("label", sa.String(128), nullable=False),
        sa.Column("confidence", sa.Numeric(6, 5), nullable=False),
        sa.Column("reason", sa.Text()),
    )
    op.create_index(
        "ix_llm_cache_template_model", "llm_cache", ["template_id", "model_version"]
    )


def downgrade() -> None:
    op.drop_index("ix_llm_cache_template_model", table_name="llm_cache")
    op.drop_table("llm_cache")
    op.create_table(
        "llm_cache",
        sa.Column("template_id", sa.String(64), primary_key=True),
        sa.Column("model_version", sa.String(64), primary_key=True),
        sa.Column("label", sa.String(128), nullable=False),
        sa.Column("confidence", sa.Numeric(6, 5), nullable=False),
        sa.Column("reason", sa.Text()),
    )
