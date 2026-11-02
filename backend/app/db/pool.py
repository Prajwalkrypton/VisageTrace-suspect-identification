import logging
import socket
from contextlib import ExitStack, contextmanager
from typing import Iterator, Optional
from urllib.parse import urlparse

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.config import settings
from app.errors import DB_UNAVAILABLE_EXCEPTIONS, ApiError

logger = logging.getLogger("visagetrace.backend.db")


def configure_conn(conn: psycopg.Connection) -> None:
    register_vector(conn)


def is_port_open(dsn: str, timeout: float = 0.2) -> bool:
    """Cheap TCP probe so a stopped database fails in milliseconds instead of waiting for the pool timeout."""
    try:
        parsed = urlparse(dsn)
        host = parsed.hostname or "127.0.0.1"
        if host == "localhost":
            host = "127.0.0.1"
        with socket.create_connection((host, parsed.port or 5432), timeout=timeout):
            return True
    except OSError:
        return False


class DbPoolManager:
    def __init__(self, dsn: str = settings.database_url):
        self.dsn = dsn
        self.pool: Optional[ConnectionPool] = None

    def start(self) -> None:
        if self.pool is not None:
            return
        try:
            # min_size=0 and check_connection: after a database restart, dead connections are discarded on checkout
            # and new ones are opened, so the API recovers without restarting uvicorn.
            self.pool = ConnectionPool(
                conninfo=self.dsn,
                min_size=0,
                max_size=10,
                open=False,
                configure=configure_conn,
                check=ConnectionPool.check_connection,
                timeout=2.0,
            )
            self.pool.open(wait=False)
        except Exception as e:
            logger.warning("could not initialise connection pool: %s", e)
            self.pool = None

    def close(self) -> None:
        if self.pool is not None:
            try:
                self.pool.close(timeout=0.5)
            except Exception:
                pass
            self.pool = None

    def is_healthy(self) -> bool:
        if not is_port_open(self.dsn):
            return False
        # Second attempt: the first checkout after a database restart can hand out a connection that died with it.
        for _ in range(2):
            try:
                with self.get_connection() as conn:
                    row = conn.execute("SELECT 1").fetchone()
                    return row is not None and row[0] == 1
            except Exception:
                continue
        return False

    @contextmanager
    def get_connection(self) -> Iterator[psycopg.Connection]:
        if not is_port_open(self.dsn):
            raise ApiError(503, "db_unavailable", "Database is unreachable")
        if self.pool is None:
            self.start()
        if self.pool is None:
            raise ApiError(503, "db_unavailable", "Database connection pool is not available")
        with ExitStack() as stack:
            try:
                conn = stack.enter_context(self.pool.connection())
            except DB_UNAVAILABLE_EXCEPTIONS as e:
                logger.warning("database checkout failed: %s", type(e).__name__)
                raise ApiError(503, "db_unavailable", "Database is unreachable") from e
            yield conn


db_manager = DbPoolManager()
