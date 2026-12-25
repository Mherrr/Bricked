"""Alembic entry point. `python -m bricked.server.migrations "message"` writes a new revision."""

from alembic import context

from bricked.server.db import UTC, Base, engine



def _plain_types(kind, item, _context):
    """Our UTC type is ordinary timestamptz in the database; write migrations that way."""
    return "sa.DateTime(timezone=True)" if kind == "type" and isinstance(item, UTC) else False


connectable = context.config.attributes.get("engine") or engine()
with connectable.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, render_item=_plain_types,
                      render_as_batch=connection.dialect.name == "sqlite")
    with context.begin_transaction():
        if connection.dialect.name == "postgresql":     # several processes may start at once
            connection.exec_driver_sql("SELECT pg_advisory_xact_lock(727274)")
        context.run_migrations()
    connection.commit()
