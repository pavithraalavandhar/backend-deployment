"""Separate vector stores for retrieval and ingestion.

Read-only store:
    Used by semantic retrieval.

Write-capable store:
    Used by document ingestion and deletion.

Both stores access the same persisted pgvector table.
"""

import logging
import os

from functools import lru_cache

from sqlalchemy.engine import URL

from app.config import get_settings


logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. Database connection strings
# --------------------------------------------------

def _connection_strings(
    user: str,
    password: str,
) -> tuple[str, str]:

    s = get_settings()

    sync_url = URL.create(
        "postgresql+psycopg2",
        username=user,
        password=password,
        host=s.db_host,
        port=s.db_port,
        database=s.db_name,
        query={
            "sslmode": s.db_sslmode,
        },
    )

    async_url = URL.create(
        "postgresql+asyncpg",
        username=user,
        password=password,
        host=s.db_host,
        port=s.db_port,
        database=s.db_name,
        query={
            "ssl": s.db_sslmode,
        },
    )

    return (
        sync_url.render_as_string(hide_password=False),
        async_url.render_as_string(hide_password=False),
    )


# --------------------------------------------------
# 2. Read-only vector store
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_read_vector_store():

    """Vector store for semantic evidence retrieval.

    Does not create database objects.
    """

    from llama_index.vector_stores.postgres import (
        PGVectorStore,
    )

    s = get_settings()

    logger.info(
        "VECTOR_STORE | initializing read-only store"
    )

    connection_string, async_connection_string = (
        _connection_strings(
            user=s.db_user,
            password=s.db_password,
        )
    )

    return PGVectorStore.from_params(

        connection_string=connection_string,

        async_connection_string=async_connection_string,

        table_name=s.db_table_name,

        embed_dim=s.embed_dim,

        perform_setup=False,
    )


# --------------------------------------------------
# 3. Write-capable vector store
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_vector_store():

    """Vector store for document ingestion and deletion.

    Preserves the existing ingestion interface.
    """

    from llama_index.vector_stores.postgres import (
        PGVectorStore,
    )

    s = get_settings()

    logger.info(
        "VECTOR_STORE | initializing ingestion store"
    )

    connection_string, async_connection_string = (
        _connection_strings(
            user=s.ingest_user,
            password=s.ingest_password,
        )
    )

    return PGVectorStore.from_params(

        connection_string=connection_string,

        async_connection_string=async_connection_string,

        table_name=s.db_table_name,

        embed_dim=s.embed_dim,

        perform_setup=(
            os.getenv(
                "DB_VECTOR_SETUP",
                "false",
            ).lower() == "true"
        ),
    )