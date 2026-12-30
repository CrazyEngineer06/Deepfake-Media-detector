"""PostgreSQL connection check. The schema arrives with the first detection endpoint."""

import logging

import psycopg

from common.config import Settings

logger = logging.getLogger(__name__)


def database_is_available(settings: Settings) -> bool:
    try:
        with psycopg.connect(
            host=settings.db_host,
            port=settings.db_port,
            dbname=settings.db_name,
            user=settings.db_user,
            password=settings.db_password.get_secret_value(),
            connect_timeout=2,
        ) as connection:
            connection.execute("SELECT 1")
        return True
    except psycopg.Error as exc:
        logger.warning("Database check failed: %s", type(exc).__name__)
        return False
