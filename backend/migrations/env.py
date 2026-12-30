from alembic import context

from backend.database import Base, make_engine
from common.config import get_settings

with make_engine(get_settings().database_url).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
