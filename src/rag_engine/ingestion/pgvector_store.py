"""Postgres/Supabase pgvector store client for storing chunk embeddings and metadata."""

import json
import re
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from rag_engine.ingestion.models import DocumentChunk
from rag_engine.security.models import Role, UserPrincipal
from rag_engine.security.private_mode import validate_private_endpoint

if TYPE_CHECKING:
    from rag_engine.retrieval.models import MetadataFilter

_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_table_name(name: str) -> str:
    if not _TABLE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid pgvector table name '{name}'. Use only letters, digits, and underscores."
        )
    return name


def _format_vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


def build_pg_where_clause(
    filters: Optional["MetadataFilter"] = None,
    user: Optional[UserPrincipal] = None,
) -> tuple[str, list[Any]]:
    """Build parameterized SQL WHERE conditions for metadata and ACL filters."""
    clauses: list[str] = []
    params: list[Any] = []

    if filters:
        if filters.doc_ids:
            clauses.append("payload->>'doc_id' = ANY(%s)")
            params.append(list(filters.doc_ids))
        if filters.filenames:
            clauses.append("payload->>'filename' = ANY(%s)")
            params.append(list(filters.filenames))
        if filters.file_types:
            clauses.append("payload->>'file_type' = ANY(%s)")
            params.append([ft.value for ft in filters.file_types])
        if filters.section_titles:
            clauses.append("payload->>'section_title' = ANY(%s)")
            params.append(list(filters.section_titles))
        if filters.ocr_used is not None:
            clauses.append("(payload->>'ocr_used')::boolean = %s")
            params.append(filters.ocr_used)
        if filters.page_min is not None:
            clauses.append("(payload->>'page_start')::int >= %s")
            params.append(filters.page_min)
        if filters.page_max is not None:
            clauses.append("(payload->>'page_start')::int <= %s")
            params.append(filters.page_max)

    if user and user.role != Role.ADMIN:
        acl_parts = [
            "COALESCE(payload->>'visibility', 'internal') IN ('public', 'internal')",
            "payload->>'owner_id' = %s",
            "COALESCE(payload->'allowed_users', '[]'::jsonb) ? %s",
            "COALESCE(payload->'allowed_roles', '[]'::jsonb) ? %s",
        ]
        params.extend([user.user_id, user.user_id, user.role.value])
        if user.groups:
            acl_parts.append("COALESCE(payload->'allowed_groups', '[]'::jsonb) ?| %s")
            params.append(list(user.groups))
        clauses.append("(" + " OR ".join(acl_parts) + ")")

    if not clauses:
        return "", []
    return "WHERE " + " AND ".join(clauses), params


class PgVectorStore:
    """Manages Supabase/Postgres pgvector table setup, upserts, and similarity search."""

    def __init__(
        self,
        database_url: str,
        table_name: str = "enterprise_documents",
        private_mode: bool = False,
        conn_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        if not database_url:
            raise ValueError("DATABASE_URL is required for PgVectorStore.")
        validate_private_endpoint(database_url, private_mode=private_mode, service_name="Postgres")
        self.database_url = database_url
        self.table_name = _validate_table_name(table_name)
        self.collection_name = self.table_name
        self._conn_factory = conn_factory
        self._initialized_dim: Optional[int] = None

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._conn_factory is not None:
            conn = self._conn_factory()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return

        import psycopg

        with psycopg.connect(self.database_url) as conn:
            yield conn

    def _table_exists(self, cur: Any) -> bool:
        cur.execute("SELECT to_regclass(%s)", (self.table_name,))
        row = cur.fetchone()
        return bool(row and row[0] is not None)

    def ensure_collection(self, vector_size: int) -> None:
        """Create pgvector extension, chunk table, and doc_id index if missing."""
        if self._initialized_dim == vector_size:
            return
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        embedding vector({int(vector_size)}) NOT NULL,
                        payload JSONB NOT NULL
                    )
                    """
                )
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_doc_id "
                    f"ON {self.table_name} (doc_id)"
                )
        self._initialized_dim = vector_size

    def delete_document(self, doc_id: str) -> None:
        """Remove all stored chunks belonging to doc_id."""
        with self._connection() as conn:
            with conn.cursor() as cur:
                if not self._table_exists(cur):
                    return
                cur.execute(f"DELETE FROM {self.table_name} WHERE doc_id = %s", (doc_id,))

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        replace_existing: bool = True,
    ) -> int:
        """Store chunk vectors and payloads in Postgres/Supabase."""
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        self.ensure_collection(vector_size=len(vectors[0]))

        with self._connection() as conn:
            with conn.cursor() as cur:
                if replace_existing:
                    for doc_id in {chunk.doc_id for chunk in chunks}:
                        cur.execute(
                            f"DELETE FROM {self.table_name} WHERE doc_id = %s",
                            (doc_id,),
                        )

                sql = f"""
                    INSERT INTO {self.table_name} (chunk_id, doc_id, embedding, payload)
                    VALUES (%s, %s, %s::vector, %s::jsonb)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        doc_id = EXCLUDED.doc_id,
                        embedding = EXCLUDED.embedding,
                        payload = EXCLUDED.payload
                """
                rows = [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        _format_vector_literal(vector),
                        json.dumps(chunk.to_qdrant_payload()),
                    )
                    for chunk, vector in zip(chunks, vectors)
                ]
                cur.executemany(sql, rows)
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        query_filter: Optional[Any] = None,
        filters: Optional["MetadataFilter"] = None,
        user: Optional[UserPrincipal] = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Query pgvector by cosine similarity, returning (payload, score) pairs."""
        del query_filter  # Qdrant-specific filter unused by PgVectorStore
        vec_literal = _format_vector_literal(query_vector)
        where_sql, filter_params = build_pg_where_clause(filters=filters, user=user)

        with self._connection() as conn:
            with conn.cursor() as cur:
                if not self._table_exists(cur):
                    return []
                sql = f"""
                    SELECT payload, 1 - (embedding <=> %s::vector) AS score
                    FROM {self.table_name}
                    {where_sql}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                cur.execute(sql, [vec_literal, *filter_params, vec_literal, int(limit)])
                rows = cur.fetchall()
        return [(dict(row[0] or {}), float(row[1])) for row in rows]

    def scroll_all_payloads(self, batch_size: int = 256) -> list[dict[str, Any]]:
        """Retrieve all stored payloads from the table for BM25 index hydration."""
        del batch_size
        with self._connection() as conn:
            with conn.cursor() as cur:
                if not self._table_exists(cur):
                    return []
                cur.execute(f"SELECT payload FROM {self.table_name}")
                rows = cur.fetchall()
        return [dict(row[0]) for row in rows if row[0]]

    def get_document_payloads(self, doc_id: str) -> list[dict[str, Any]]:
        """Return stored payloads for a specific doc_id."""
        with self._connection() as conn:
            with conn.cursor() as cur:
                if not self._table_exists(cur):
                    return []
                cur.execute(
                    f"SELECT payload FROM {self.table_name} WHERE doc_id = %s",
                    (doc_id,),
                )
                rows = cur.fetchall()
        return [dict(row[0]) for row in rows if row[0]]

    def update_document_payload(self, doc_id: str, payload_updates: dict[str, Any]) -> None:
        """Merge metadata/ACL payload updates into all chunks belonging to doc_id."""
        with self._connection() as conn:
            with conn.cursor() as cur:
                if not self._table_exists(cur):
                    return
                cur.execute(
                    f"UPDATE {self.table_name} SET payload = payload || %s::jsonb WHERE doc_id = %s",
                    (json.dumps(payload_updates), doc_id),
                )

    def collection_stats(self) -> dict[str, Any]:
        """Return basic table statistics."""
        with self._connection() as conn:
            with conn.cursor() as cur:
                if not self._table_exists(cur):
                    return {
                        "collection": self.table_name,
                        "backend": "pgvector",
                        "exists": False,
                        "points_count": 0,
                    }
                cur.execute(f"SELECT COUNT(*) FROM {self.table_name}")
                count = int(cur.fetchone()[0])
        return {
            "collection": self.table_name,
            "backend": "pgvector",
            "exists": True,
            "points_count": count,
            "status": "green",
        }
