import json
import logging
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import duckdb

from ._attributes import (
    AttributeFilter,
    AttributeSpec,
    AttributesSchemaSpec,
    AttributeType,
    AttributeValue,
    attributes_spec_from_json_dict,
    attributes_spec_to_json_dict,
    coerce_attribute_value_for_output,
    compile_filter_to_sql,
    duckdb_sql_type_for_attribute_type,
    filterable_attribute_paths,
    merge_attribute_values,
    normalize_attributes_spec,
)
from ._files import FileAttributes, read_files
from ._ranking import candidate_count, fuse, select_chunks
from ._store import BaseStore, WriteResult
from ._store_metadata import (
    EmbeddedAttributesStoreMetadata,
    attributes_schema_from_spec,
)
from .chunk import Chunk, MarkdownChunk, Metric, RetrievedChunk
from .chunker import MarkdownChunker
from .crawl import RootsInput
from .document import ChunkedMarkdownDocument, Document
from .embedding import EmbeddingProvider, EmbedInputType, embedding_from_config
from .reranker import Reranker

logger = logging.getLogger(__name__)

_RESERVED_SYSTEM_COLUMNS = {
    "chunk_id",
    "context",
    "embedding",
    "origin",
    "text",
    "start_index",
    "end_index",
    "char_count",
    "metric_name",
    "metric_value",
}

_FILTERABLE_BASE_COLUMNS = {
    "chunk_id",
    "origin",
    "start_index",
    "end_index",
    "char_count",
    "context",
}


@dataclass(repr=False)
class DuckDBMarkdownChunk(MarkdownChunk):
    """MarkdownChunk with DuckDB-specific fields for database storage"""

    def __init__(
        self,
        text: str,
        start_index: int,
        end_index: int,
        context=None,
        char_count=None,
        origin=None,
        attributes=None,
    ):
        if char_count is None:
            char_count = len(text)

        super().__init__(
            text=text,
            start_index=start_index,
            end_index=end_index,
            char_count=char_count,
            context=context,
            origin=origin,
            attributes=attributes,
        )


@dataclass(repr=False)
class RetrievedDuckDBMarkdownChunk(DuckDBMarkdownChunk, RetrievedChunk):
    """DuckDBMarkdownChunk with retrieval metrics"""

    def __init__(
        self,
        text: str,
        start_index: int,
        end_index: int,
        context=None,
        char_count=None,
        origin=None,
        metrics=None,
        chunk_ids=None,
        attributes=None,
    ):
        # Initialize DuckDBMarkdownChunk
        super().__init__(
            text=text,
            start_index=start_index,
            end_index=end_index,
            context=context,
            char_count=char_count,
            origin=origin,
            attributes=attributes,
        )

        # Initialize metrics
        if metrics is None:
            metrics = []
        self.metrics = metrics
        if chunk_ids is None:
            chunk_ids = []
        self.chunk_ids = chunk_ids


@dataclass
class DuckDBStoreMetadata(EmbeddedAttributesStoreMetadata):
    name: str
    title: str
    embed: EmbeddingProvider | None
    attributes: dict[str, AttributeSpec]

    @property
    def attributes_spec(self) -> dict[str, AttributeSpec]:
        return self.attributes

    @property
    def attributes_schema(self) -> dict[str, AttributeType]:
        return attributes_schema_from_spec(self.attributes)


class VSSMethod(StrEnum):
    COSINE_DISTANCE = "cosine_distance"
    EUCLIDEAN_DISTANCE = "euclidean_distance"
    NEGATIVE_INNER_PRODUCT = "negative_inner_product"


class IndexType(StrEnum):
    BM25 = "bm25"
    HNSW = "hnsw"


class DuckDBStore(BaseStore):
    """A vector store backed by DuckDB.

    DuckDBStore provides local vector storage with support for both
    semantic search (using embeddings) and full-text search (using BM25).
    Data is persisted to a DuckDB database file.

    Examples
    --------
    ```{python}
    #| eval: false
    from raghilda.store import DuckDBStore
    from raghilda.embedding import EmbeddingOpenAI

    # Create a new store with embeddings
    store = DuckDBStore.create(
        location="my_store.db",
        embed=EmbeddingOpenAI(),
    )

    # Insert a chunked document
    from raghilda.document import MarkdownDocument
    from raghilda.chunker import MarkdownChunker

    doc = MarkdownDocument(
        origin="https://example.com/doc1.md",
        content="# Example\n\nThis is a sample document.",
    )
    store.upsert(MarkdownChunker().chunk(doc))

    # Build indexes before retrieval
    store.build_index()

    # Retrieve similar chunks
    chunks = store.retrieve("How do I use this?", top_k=5)
    ```
    """

    @staticmethod
    def connect(
        location: str | Path = ":memory:",
        read_only: bool = False,
    ):
        """Connect to an existing DuckDB store.

        Parameters
        ----------
        location
            Path to the DuckDB database file.
        read_only
            Whether to open the database in read-only mode.
        Returns
        -------
        DuckDBStore
            A connected store instance.
        """
        con = duckdb.connect(database=location, read_only=read_only)
        _check_is_raghilda_con(con)
        _load_extensions_for_existing_indexes(con)

        row = con.execute(
            "SELECT name, title, embed_config, attributes_schema_json FROM metadata"
        ).fetchone()

        if row is None:
            raise ValueError("No metadata found in the database")

        name, title, embed_config_json, attributes_schema_json = row

        # Restore embedding provider from config
        embed = None
        if embed_config_json is not None:
            embed_config = json.loads(embed_config_json)
            try:
                embed = embedding_from_config(embed_config)
            except ValueError as e:
                logger.warning(f"Could not restore embedding provider: {e}")

        if attributes_schema_json is None:
            raise ValueError("Missing attributes_schema_json in metadata table")
        attributes_spec = attributes_spec_from_json_dict(
            json.loads(attributes_schema_json),
        )

        metadata = DuckDBStoreMetadata(
            name=name,
            title=title,
            embed=embed,
            attributes=attributes_spec,
        )

        return DuckDBStore(con, metadata)

    @classmethod
    def from_files(
        cls,
        paths: RootsInput,
        *,
        location: str | Path = ":memory:",
        embed: EmbeddingProvider | None = None,
        attributes: AttributesSchemaSpec | None = None,
        file_attributes: FileAttributes | None = None,
    ) -> "DuckDBStore":
        """Create and index a DuckDB store from local files.

        Reads documents, splits them with `MarkdownChunker` and builds the
        BM25 index. The returned store is ready for `retrieve()`.

        Parameters
        ----------
        paths
            A file, directory or sequence of paths. Directories are searched
            recursively for Markdown, text and PDF files. Install `raghilda[pdf]`
            for PDF conversion.
        location
            New database file or `":memory:"` (default). Use `connect()` to
            reopen an existing store.
        embed
            Optional embedding provider for hybrid search. The default is
            keyword search.
        attributes
            Optional attribute schema as in `create()`.
        file_attributes
            Function mapping the resolved path of a file to its attributes.
        """
        documents = read_files(paths, file_attributes)
        store = cls.create(location, embed=embed, attributes=attributes)
        try:
            store.ingest(documents, prepare=MarkdownChunker().chunk)
            store.build_index("bm25")
        except BaseException:
            store.con.close()
            raise
        return store

    @staticmethod
    def create(
        location: str | Path,
        embed: EmbeddingProvider | None,
        overwrite: bool = False,
        name: str | None = None,
        title: str | None = None,
        attributes: AttributesSchemaSpec | None = None,
    ):
        """Create a new DuckDB store.

        Parameters
        ----------
        location
            Path where the DuckDB database file will be created.
        embed
            Embedding provider for generating vector embeddings.
            If None, only full-text search will be available.
        overwrite
            Whether to overwrite an existing database at the location.
        name
            Internal name for the store.
        title
            Human-readable title for the store.
        attributes
            Optional schema for user-defined attribute columns stored per chunk.
            Example: `{"tenant": str, "priority": int}`.
            Attribute names use identifier-style syntax.
            The following names are reserved and cannot be used as attributes:
            `chunk_id`, `context`, `embedding`, `origin`, `text`,
            `start_index`, `end_index`, `char_count`, `metric_name`,
            and `metric_value`.

        Returns
        -------
        DuckDBStore
            A newly created store instance.
        """
        _overwrite_or_error(location, overwrite)
        con = duckdb.connect(database=location)

        if name is None:
            name = "raghilda_db"

        if title is None:
            title = "Raghilda DuckDB Store"

        attributes_spec = normalize_attributes_spec(
            attributes=attributes,
            reserved_columns=_RESERVED_SYSTEM_COLUMNS,
        )
        attributes_schema = {
            key: spec.attribute_type for key, spec in attributes_spec.items()
        }

        if embed is None:
            embedding_column_sql = None
        else:
            embedding_size = len(embed.embed(["foo"])[0])
            embedding_column_sql = f"embedding FLOAT[{embedding_size}]"

        # Get embed config as JSON if provider is given
        embed_config_json = None
        if embed is not None:
            embed_config_json = json.dumps(embed.get_config())

        attributes_schema_json = json.dumps(
            attributes_spec_to_json_dict(attributes_spec)
        )
        attribute_column_defs_sql = _duckdb_attribute_column_defs(
            attributes_schema=attributes_schema,
        )
        tail_columns = list(attribute_column_defs_sql)
        if embedding_column_sql is not None:
            tail_columns.append(embedding_column_sql)
        tail_columns_sql = ""
        if tail_columns:
            tail_columns_sql = ",\n            " + ",\n            ".join(tail_columns)

        con.execute(
            f"""
        CREATE SEQUENCE chunk_id_seq START 1; -- need a unique id for fts

        CREATE OR REPLACE TABLE metadata (
            name VARCHAR,
            title VARCHAR,
            embed_config VARCHAR,
            attributes_schema_json VARCHAR,
            bm25_index_is_current BOOLEAN DEFAULT FALSE
        );

        CREATE OR REPLACE TABLE documents (
            origin VARCHAR PRIMARY KEY,
            text VARCHAR
        );

        CREATE OR REPLACE TABLE embeddings (
            origin VARCHAR NOT NULL,
            FOREIGN KEY (origin) REFERENCES documents (origin),
            chunk_id INTEGER DEFAULT nextval('chunk_id_seq'),
            start_index INTEGER,
            end_index INTEGER,
            char_count INTEGER,
            PRIMARY KEY (origin, start_index, end_index),
            context VARCHAR{tail_columns_sql}
        );

        CREATE OR REPLACE VIEW chunks AS (
            SELECT
            d.origin as origin,
            e.*,
            d.text[e.start_index + 1:e.end_index] as text
            FROM
            documents d
            JOIN
            embeddings e
            USING
            (origin)
        );
        """
        )

        # Insert metadata
        con.execute(
            """
            INSERT INTO metadata (
                name,
                title,
                embed_config,
                attributes_schema_json,
                bm25_index_is_current
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                name,
                title,
                embed_config_json,
                attributes_schema_json,
                False,
            ],
        )

        return DuckDBStore(
            con,
            DuckDBStoreMetadata(
                name=name,
                title=title,
                embed=embed,
                attributes=attributes_spec,
            ),
        )

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        metadata: EmbeddedAttributesStoreMetadata,
    ):
        self.con = con
        self.metadata = metadata
        _validate_required_schema(
            con=self.con,
            attributes_schema=self.metadata.attributes_schema,
            require_embedding=self.metadata.embed is not None,
        )
        self._db_lock = threading.RLock()
        # Best-effort BM25 state for this handle. We intentionally avoid a
        # metadata read on every retrieval; multiple live stores per DB file
        # are unsupported and are not kept in sync.
        self._has_bm25_index = _read_bm25_index_state(self.con)

    def upsert(
        self,
        document: Document,
        *,
        skip_if_unchanged: bool = True,
    ) -> WriteResult[ChunkedMarkdownDocument]:
        """Upsert a document into the store.

        The document must be a :py:class:`~raghilda.document.ChunkedMarkdownDocument`.
        Use :py:class:`~raghilda.chunker.MarkdownChunker` to chunk a
        :py:class:`~raghilda.document.MarkdownDocument` before upserting.

        Parameters
        ----------
        document
            The chunked document to upsert.
        skip_if_unchanged
            If True (default), skip the write when the existing document
            for the same origin already has identical content and
            chunk layout. This avoids re-computing embeddings.
        """
        if not isinstance(document, ChunkedMarkdownDocument):
            raise NotImplementedError(
                f"Upsert not implemented for type {type(document)}"
            )
        if not isinstance(document.origin, str) or not document.origin:
            raise ValueError("document.origin must be a non-empty string for upsert().")
        if len(document.chunks) == 0:
            raise ValueError("Document must contain at least one chunk.")
        for chunk in document.chunks:
            _validate_chunk_against_document(
                document_origin=document.origin,
                content=document.content,
                chunk=chunk,
            )

        # DuckDB connections are not thread-safe for reads or writes.
        # Hold the lock here to avoid unnecessary embedding work when the
        # existing stored content/chunk layout is identical.
        with self._db_lock:
            existing_rows = self._get_existing_documents_by_origin(document.origin)
            existing = existing_rows[0] if existing_rows else None
            if (
                skip_if_unchanged
                and existing is not None
                and existing["text"] == document.content
                and self._chunk_layout_matches_existing(
                    chunked_doc=document,
                    origin=existing["origin"],
                )
            ):
                current_document = self._load_document_snapshot(
                    origin=existing["origin"],
                    text=existing["text"],
                )
                return WriteResult(
                    action="skipped",
                    document=current_document,
                )

        doc_row, chunk_rows = self._prepare_chunked_document_rows(document)

        with self._db_lock:
            existing_rows = self._get_existing_documents_by_origin(document.origin)
            existing = existing_rows[0] if existing_rows else None
            if (
                skip_if_unchanged
                and existing is not None
                and existing["text"] == document.content
                and self._chunk_layout_matches_existing(
                    chunked_doc=document,
                    origin=existing["origin"],
                )
            ):
                current_document = self._load_document_snapshot(
                    origin=existing["origin"],
                    text=existing["text"],
                )
                return WriteResult(
                    action="skipped",
                    document=current_document,
                )

            action = "inserted"
            replaced_document: ChunkedMarkdownDocument | None = None
            if existing is not None:
                action = "replaced"
                replaced_document = self._load_document_snapshot(
                    origin=existing["origin"],
                    text=existing["text"],
                )

            try:
                self.con.begin()
                if action == "replaced":
                    self.con.execute(
                        "DELETE FROM embeddings WHERE origin = ?",
                        [doc_row["origin"]],
                    )
                    self.con.execute(
                        "UPDATE documents SET text = ? WHERE origin = ?",
                        [doc_row["text"], doc_row["origin"]],
                    )
                else:
                    _duckdb_append(self.con, "documents", [doc_row])
                _duckdb_append(self.con, "embeddings", chunk_rows)
                _set_bm25_index_state(self.con, False)
                self.con.commit()
                # DuckDB FTS materializes BM25 state in side tables and does not
                # refresh it after writes, while HNSW indexes are maintained.
                self._has_bm25_index = False
            except Exception:
                try:
                    self.con.rollback()
                except duckdb.Error as rollback_error:
                    logger.warning(
                        "Failed to roll back DuckDB transaction: %s",
                        rollback_error,
                    )
                raise

            current_document = self._load_document_snapshot(
                origin=str(doc_row["origin"]),
                text=document.content,
            )
            return WriteResult(
                action=action,
                document=current_document,
                replaced_document=replaced_document,
            )

    def _prepare_chunked_document_rows(
        self,
        chunked_doc: ChunkedMarkdownDocument,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        doc = {
            "origin": chunked_doc.origin,
            "text": chunked_doc.content,
        }
        chunks = [asdict(chunk) for chunk in chunked_doc.chunks]

        resolved_chunk_attributes: list[dict[str, AttributeValue]] = []
        for chunk in chunked_doc.chunks:
            chunk_attributes = getattr(chunk, "attributes", None)
            resolved_chunk_attributes.append(
                merge_attribute_values(
                    attributes_spec=self.metadata.attributes_spec,
                    sources=[chunked_doc.attributes, chunk_attributes],
                )
            )

        embedded_chunks = None
        chunk_texts = [chunk.text for chunk in chunked_doc.chunks]
        if self.metadata.embed is not None:
            embedded_chunks = self.metadata.embed.embed(
                chunk_texts, EmbedInputType.DOCUMENT
            )
            if len(embedded_chunks) != len(chunks):
                raise ValueError(
                    "Embedding provider must return exactly one embedding per chunk "
                    f"(got {len(embedded_chunks)} embeddings for {len(chunks)} chunks)"
                )

        chunk_rows: list[dict[str, Any]] = []
        for index, chunk_data in enumerate(chunks):
            row = dict(chunk_data)

            row.pop("attributes", None)
            row.pop("text", None)
            row.pop("id", None)
            row.pop("origin", None)
            row.pop("chunk_ids", None)

            if embedded_chunks is not None:
                row["embedding"] = embedded_chunks[index]
            else:
                row.pop("embedding", None)

            for column in self.metadata.attributes_schema:
                row[column] = resolved_chunk_attributes[index][column]

            row["origin"] = doc["origin"]
            chunk_rows.append(row)

        return doc, chunk_rows

    def _get_existing_documents_by_origin(self, origin: str) -> list[dict[str, str]]:
        rows = self.con.execute(
            "SELECT origin, text FROM documents WHERE origin = ? ORDER BY origin",
            [origin],
        ).fetchall()
        return [
            {
                "origin": row[0],
                "text": row[1],
            }
            for row in rows
        ]

    def _chunk_layout_matches_existing(
        self, *, chunked_doc: ChunkedMarkdownDocument, origin: str
    ) -> bool:
        incoming = self._chunk_layout_records(chunked_doc)
        existing = self._chunk_layout_records_from_store(origin)
        return incoming == existing

    def _chunk_layout_records(
        self, chunked_doc: ChunkedMarkdownDocument
    ) -> list[tuple[Any, ...]]:
        records: list[tuple[Any, ...]] = []
        attributes_columns = list(self.metadata.attributes_schema)
        for chunk in chunked_doc.chunks:
            resolved = merge_attribute_values(
                attributes_spec=self.metadata.attributes_spec,
                sources=[chunked_doc.attributes, chunk.attributes],
            )
            row: list[Any] = [
                chunk.start_index,
                chunk.end_index,
                chunk.char_count,
                chunk.context,
            ]
            row.extend(
                self._coerce_chunk_layout_attribute_value(col, resolved[col])
                for col in attributes_columns
            )
            records.append(tuple(row))
        records.sort(key=lambda item: (item[0], item[1]))
        return records

    def _chunk_layout_records_from_store(self, origin: str) -> list[tuple[Any, ...]]:
        attributes_columns = list(self.metadata.attributes_schema)
        attribute_select = ", ".join(
            _quote_identifier(col) for col in attributes_columns
        )
        if attribute_select:
            attribute_select = ", " + attribute_select
        result = self.con.execute(
            f"""
            SELECT
                e.start_index,
                e.end_index,
                e.char_count,
                e.context
                {attribute_select}
            FROM embeddings e
            WHERE e.origin = ?
            ORDER BY e.start_index, e.end_index
            """,
            [origin],
        )
        rows = result.fetchall()
        records: list[tuple[Any, ...]] = []
        for row in rows:
            start_index = int(row[0])
            end_index = int(row[1])
            char_count = int(row[2])
            context = row[3]
            attribute_values = [
                self._coerce_chunk_layout_attribute_value(col, row[4 + idx])
                for idx, col in enumerate(attributes_columns)
            ]
            records.append(
                (start_index, end_index, char_count, context, *attribute_values)
            )
        return records

    def _coerce_chunk_layout_attribute_value(self, column: str, value: Any) -> Any:
        return coerce_attribute_value_for_output(
            column,
            value,
            self.metadata.attributes_schema[column],
        )

    def _load_document_snapshot(
        self, *, origin: str, text: str
    ) -> ChunkedMarkdownDocument:
        attribute_columns = list(self.metadata.attributes_schema)
        attribute_select = ", ".join(
            _quote_identifier(col) for col in attribute_columns
        )
        if attribute_select:
            attribute_select = ", " + attribute_select
        result = self.con.execute(
            f"""
            SELECT
                start_index,
                end_index,
                char_count,
                context
                {attribute_select}
            FROM embeddings
            WHERE origin = ?
            ORDER BY start_index, end_index
            """,
            [origin],
        )
        rows = result.fetchall()
        if result.description is None:
            raise RuntimeError("Failed to load replaced document snapshot.")
        columns = [desc[0] for desc in result.description]

        chunks: list[Chunk] = []
        document_attributes: dict[str, Any] = {}
        for row in rows:
            row_dict = dict(zip(columns, row))
            attributes = {
                key: row_dict[key] for key in attribute_columns if key in row_dict
            }
            for key, value in attributes.items():
                if key not in document_attributes or document_attributes[key] is None:
                    document_attributes[key] = value
            start_index = int(row_dict["start_index"])
            end_index = int(row_dict["end_index"])
            chunk_text = _slice_chunk_text(
                text,
                start_index=start_index,
                end_index=end_index,
            )
            chunks.append(
                MarkdownChunk(
                    start_index=start_index,
                    end_index=end_index,
                    text=chunk_text,
                    char_count=int(row_dict["char_count"]),
                    context=row_dict.get("context"),
                    origin=origin,
                    attributes=attributes or None,
                )
            )

        return ChunkedMarkdownDocument(
            origin=origin,
            content=text,
            attributes=document_attributes or None,
            chunks=chunks,
        )

    def retrieve(
        self,
        text: str,
        top_k: int = 3,
        *,
        deoverlap: bool = True,
        attributes_filter: AttributeFilter | None = None,
        reranker: Reranker | None = None,
    ) -> Sequence[RetrievedDuckDBMarkdownChunk]:
        """Retrieve the most similar chunks to the given text.

        Without embeddings the store uses BM25 alone. With embeddings,
        it combines vector and keyword rankings using weighted reciprocal
        rank fusion. A chunk found by both searches appears once and gets
        credit for both matches. Vector rank gets twice the weight of keyword
        rank. See [Ranking and reranking](../user-guide/ranking-and-reranking.qmd)
        for a worked example.

        Filters apply first. When combining searches or reranking, each search
        supplies up to `max(20, top_k)` candidates. By default (`reranker=None`),
        the store selects up to `top_k` chunks in rank order. If you supply a
        reranker, its scores determine the order before the limit is applied.

        Parameters
        ----------
        text
            The query text to search for.
        top_k
            Maximum number of ranked chunks to select across both searches.
            Merging overlapping chunks can reduce the final count.
        deoverlap
            If True (default), merge overlapping chunks from the same document.
            Overlapping chunks are identified by their `start_index` and `end_index`
            positions. When merged, the resulting chunk spans the union of the
            original ranges, combines metrics, and aggregates attribute values
            into per-chunk lists in start-order. The `context` value is kept
            from the first chunk in each merged overlap group.
        attributes_filter
            Optional filter to scope retrieval using attribute columns.
            Can be a SQL-like string or a dict AST.
            Example string: `"tenant = 'docs' AND priority >= 2"`.
            Supports declared attributes plus built-in columns:
            `chunk_id`, `origin`, `start_index`, `end_index`, `char_count`,
            and `context`.
        reranker
            Optional callable that takes the query and a list of passage texts.
            Return one score per passage in the same order. Higher scores rank first.

        Returns
        -------
        Sequence[RetrievedDuckDBMarkdownChunk]
            The retrieved chunks with their relevance metrics.
        """
        embed = self.metadata.embed
        limit = candidate_count(top_k, reranker, hybrid=embed is not None)
        # Embed outside the lock, then read both rankings together so an
        # upsert cannot mix chunks from two versions of the same document.
        vector = (
            embed.embed([text], EmbedInputType.QUERY)[0] if embed is not None else None
        )
        with self._db_lock:
            chunks = self.retrieve_bm25(
                text, limit, attributes_filter=attributes_filter
            )
            vectors = (
                self.retrieve_vss(vector, limit, attributes_filter=attributes_filter)
                if vector is not None
                else None
            )
        # Unfiltered DuckDB BM25 results can include rows with no keyword match.
        chunks = [chunk for chunk in chunks if chunk.metrics[0].value is not None]
        if vectors is not None:
            chunks = fuse(chunks, vectors)

        return select_chunks(
            text, chunks, top_k, reranker=reranker, deoverlap=deoverlap
        )

    def retrieve_vss(
        self,
        query: str | Sequence[float],
        top_k: int,
        *,
        method: VSSMethod = VSSMethod.COSINE_DISTANCE,
        attributes_filter: AttributeFilter | None = None,
    ) -> list[RetrievedDuckDBMarkdownChunk]:
        """Retrieve chunks using vector similarity search.

        Uses DuckDB's `vss` extension for vector similarity search.
        See https://duckdb.org/docs/extensions/vss.html for more details.

        Parameters
        ----------
        query
            The query text or embedding vector. If a string is provided,
            it will be embedded using the store's embedding provider.
        top_k
            The maximum number of chunks to return.
        method
            The similarity method to use. Options are:
            - `COSINE_DISTANCE`: Cosine distance (default)
            - `EUCLIDEAN_DISTANCE`: L2/Euclidean distance
            - `NEGATIVE_INNER_PRODUCT`: Negative dot product
        attributes_filter
            Optional attribute filter as SQL-like string or dict AST.
            Supports declared attributes plus built-in columns:
            `chunk_id`, `origin`, `start_index`, `end_index`, `char_count`,
            and `context`.

        Returns
        -------
        list[RetrievedDuckDBMarkdownChunk]
            The most similar chunks with similarity metrics.

        Raises
        ------
        ValueError
            If query is a string but no embedding provider is configured.
        """
        if isinstance(query, str):
            if self.metadata.embed is None:
                raise ValueError("No embedding function available in the store")
            query = self.metadata.embed.embed([query], EmbedInputType.QUERY)[0]

        func, order = _vss_method_info(method)
        allowed_filter_columns = self._filterable_columns()
        compiled_filter = compile_filter_to_sql(
            attributes_filter,
            allowed_columns=allowed_filter_columns,
        )
        attribute_select = _attributes_select_clause(
            alias="e", attributes_schema=self.metadata.attributes_schema
        )
        query_vector = f"[{','.join(str(x) for x in query)}]::FLOAT[{len(query)}]"

        # Documents written while the provider was unavailable can still
        # match by keyword, but have no vector to compare.
        if compiled_filter is None:
            where_clause = ""
            source_sql = f"""
            (
                SELECT
                    *,
                    {func}(embedding, {query_vector}) AS metric_value
                FROM embeddings
                WHERE embedding IS NOT NULL
                ORDER BY metric_value {order}
                LIMIT {top_k}
            ) AS e
            """
            metric_value_sql = "e.metric_value"
        else:
            source_sql = "embeddings e"
            where_clause = f"WHERE e.embedding IS NOT NULL AND ({compiled_filter})"
            metric_value_sql = f"{func}(e.embedding, {query_vector})"

        sql = f"""
        SELECT
            e.chunk_id,
            doc.origin AS origin,
            e.start_index,
            e.end_index,
            e.char_count,
            e.context,
            {attribute_select}
            doc.text[e.start_index + 1:e.end_index] AS text,
            '{method}' AS metric_name,
            {metric_value_sql} AS metric_value
        FROM {source_sql}
        JOIN documents doc USING (origin)
        {where_clause}
        ORDER BY metric_value {order}
        LIMIT {top_k}
        """

        with self._db_lock:
            result = self.con.execute(sql)
            rows = result.fetchall()

            if result.description is None:
                raise RuntimeError("Failed get result description.")

            columns = [desc[0] for desc in result.description]

        output: list[RetrievedDuckDBMarkdownChunk] = []
        for chunk in rows:
            chunk_dict = dict(zip(columns, chunk))
            name, value = chunk_dict.pop("metric_name"), chunk_dict.pop("metric_value")
            chunk_id = chunk_dict.pop("chunk_id", None)
            attribute_values: dict[str, AttributeValue] = {}
            for key, attribute_type in self.metadata.attributes_schema.items():
                if key in chunk_dict:
                    attribute_values[key] = coerce_attribute_value_for_output(
                        key,
                        chunk_dict.pop(key),
                        attribute_type,
                    )
            chunk_dict["chunk_ids"] = [] if chunk_id is None else [int(chunk_id)]
            chunk_dict["metrics"] = [Metric(name, value)]
            chunk_dict["attributes"] = attribute_values
            output.append(RetrievedDuckDBMarkdownChunk(**chunk_dict))

        return output

    def retrieve_bm25(
        self,
        query: str,
        top_k: int,
        *,
        k: float = 1.2,
        b: float = 0.75,
        conjunctive: bool = False,
        attributes_filter: AttributeFilter | None = None,
    ) -> list[RetrievedDuckDBMarkdownChunk]:
        """Retrieve chunks using BM25 full-text search.

        Uses DuckDB's `fts` (Full-Text Search) extension for BM25 ranking.
        See https://duckdb.org/docs/extensions/full_text_search.html for more details.

        Parameters
        ----------
        query
            The search query text.
        top_k
            The maximum number of chunks to return.
        k
            BM25 term frequency saturation parameter. Higher values increase
            the impact of term frequency. Default is 1.2.
        b
            BM25 length normalization parameter (0-1). Higher values penalize
            longer documents more. Default is 0.75.
        conjunctive
            If True, all query terms must be present (AND). If False (default),
            any query term can match (OR).
        attributes_filter
            Optional attribute filter as SQL-like string or dict AST.
            Supports declared attributes plus built-in columns:
            `chunk_id`, `origin`, `start_index`, `end_index`, `char_count`,
            and `context`.

        Returns
        -------
        list[RetrievedDuckDBMarkdownChunk]
            The matching chunks ranked by BM25 score.
        """
        allowed_filter_columns = self._filterable_columns()
        compiled_filter = compile_filter_to_sql(
            attributes_filter,
            allowed_columns=allowed_filter_columns,
        )
        where_clause = f"WHERE {compiled_filter}" if compiled_filter else ""
        metric_not_null_clause = (
            "WHERE metric_value IS NOT NULL" if compiled_filter else ""
        )
        attribute_select = _attributes_select_clause(
            alias="e", attributes_schema=self.metadata.attributes_schema
        )

        sql = f"""
        WITH ranked AS (
            SELECT
                e.chunk_id,
                doc.origin AS origin,
                e.start_index,
                e.end_index,
                e.char_count,
                e.context,
                {attribute_select}
                doc.text[e.start_index + 1:e.end_index] AS text,
                'bm25' AS metric_name,
                fts_main_chunks.match_bm25(chunk_id, $query, k := $k, b := $b, conjunctive := $conjunctive) AS metric_value
            FROM embeddings e
            JOIN documents doc USING (origin)
            {where_clause}
        )
        SELECT *
        FROM ranked
        {metric_not_null_clause}
        ORDER BY metric_value DESC
        LIMIT $top_k
        """

        with self._db_lock:
            self._require_bm25_index()
            result = self.con.execute(
                sql,
                {
                    "query": query,
                    "top_k": top_k,
                    "k": k,
                    "b": b,
                    "conjunctive": conjunctive,
                },
            )
            rows = result.fetchall()

            if result.description is None:
                raise RuntimeError("Failed get result description.")

            columns = [desc[0] for desc in result.description]

        output: list[RetrievedDuckDBMarkdownChunk] = []
        for chunk in rows:
            chunk_dict = dict(zip(columns, chunk))
            name, value = chunk_dict.pop("metric_name"), chunk_dict.pop("metric_value")
            chunk_id = chunk_dict.pop("chunk_id", None)
            attribute_values: dict[str, AttributeValue] = {}
            for key, attribute_type in self.metadata.attributes_schema.items():
                if key in chunk_dict:
                    attribute_values[key] = coerce_attribute_value_for_output(
                        key,
                        chunk_dict.pop(key),
                        attribute_type,
                    )
            chunk_dict["chunk_ids"] = [] if chunk_id is None else [int(chunk_id)]
            chunk_dict["metrics"] = [Metric(name, value)]
            chunk_dict["attributes"] = attribute_values
            output.append(RetrievedDuckDBMarkdownChunk(**chunk_dict))

        return output

    def _require_bm25_index(self) -> None:
        if not self._has_bm25_index:
            rebuild_hint = 'Call `store.build_index("bm25")`'
            if self.metadata.embed is not None:
                rebuild_hint += " or `store.build_index()`"
            raise RuntimeError(
                "DuckDBStore retrieval requires a current BM25 index. "
                f"{rebuild_hint} "
                "after inserting or updating documents and before calling "
                "`retrieve_bm25()` or `retrieve()`."
            )

    def build_index(
        self,
        type: IndexType | str | list[IndexType | str] | None = None,
    ):
        """
        Build the specified index types on the embeddings table.

        Parameters
        ----------
        type
            The type of index to build. Can be a single IndexType/string
            (`"bm25"` or `"hnsw"`) or a list of those values.
            If None, builds both BM25 and HNSW indexes.
        """
        if type is None:
            index_types = [IndexType.BM25, IndexType.HNSW]
        elif isinstance(type, (IndexType, str)):
            index_types = [_coerce_index_type(type)]
        else:
            index_types = [_coerce_index_type(item) for item in type]

        with self._db_lock:
            if IndexType.BM25 in index_types:
                self.con.execute("INSTALL FTS; LOAD FTS;")
                try:
                    self.con.begin()
                    self._create_fts_index()
                    _set_bm25_index_state(self.con, True)
                    self.con.commit()
                    self._has_bm25_index = True
                except Exception:
                    self.con.rollback()
                    raise

            if IndexType.HNSW in index_types:
                self.con.execute("INSTALL vss; LOAD vss;")
                try:
                    self.con.begin()
                    self._create_hnsw_index()
                    self.con.commit()
                except Exception:
                    self.con.rollback()
                    raise

    def _create_fts_index(self):
        self.con.execute(
            """
        ALTER VIEW chunks RENAME TO chunks_view;

        CREATE TABLE chunks AS
          SELECT chunk_id, context, text FROM chunks_view;
        """
        )

        self.con.execute(
            """
        PRAGMA create_fts_index(
          'chunks',            -- input_table
          'chunk_id',          -- input_id
          'context', 'text',   -- *input_values
          overwrite = 1
        );
        """
        )

        self.con.execute(
            """
        DROP TABLE chunks;
        ALTER VIEW chunks_view RENAME TO chunks;
        """
        )

    def _create_hnsw_index(self):
        self.con.execute(
            """
        SET hnsw_enable_experimental_persistence = true;

        DROP INDEX IF EXISTS store_hnsw_cosine_index;
        DROP INDEX IF EXISTS store_hnsw_l2sq_index;
        DROP INDEX IF EXISTS store_hnsw_ip_index;

        CREATE INDEX store_hnsw_cosine_index ON embeddings USING HNSW (embedding) WITH (metric = 'cosine');
        CREATE INDEX store_hnsw_l2sq_index   ON embeddings USING HNSW (embedding) WITH (metric = 'l2sq'); -- array_distance?
        CREATE INDEX store_hnsw_ip_index     ON embeddings USING HNSW (embedding) WITH (metric = 'ip');  -- array_dot_product
        """
        )

    def size(self) -> int:
        result = self.con.execute(
            "SELECT COUNT(DISTINCT origin) FROM documents"
        ).fetchone()
        if result is None:
            raise RuntimeError("Failed to get size of the store")
        return result[0]

    def _filterable_columns(self) -> set[str]:
        filterable_attribute_columns = filterable_attribute_paths(
            self.metadata.attributes_schema
        )
        return _FILTERABLE_BASE_COLUMNS | filterable_attribute_columns


def _attributes_select_clause(
    alias: str, attributes_schema: Mapping[str, AttributeType]
) -> str:
    if not attributes_schema:
        return ""
    parts = [f"{alias}.{_quote_identifier(column)}," for column in attributes_schema]
    return "\n            " + "\n            ".join(parts) + "\n            "


def _duckdb_attribute_column_defs(
    *,
    attributes_schema: Mapping[str, AttributeType],
) -> list[str]:
    if not attributes_schema:
        return []

    lines: list[str] = []
    for column, attribute_type in attributes_schema.items():
        sql_type = duckdb_sql_type_for_attribute_type(attribute_type)
        lines.append(f"{_quote_identifier(column)} {sql_type}")
    return lines


def _overwrite_or_error(location: str | Path, overwrite: bool) -> None:
    if location == ":memory:":
        return

    location = Path(location)
    if os.path.exists(location) or os.path.exists(location / ".wal"):
        if overwrite:
            logger.info(f"Overwriting existing database at: {location}")
            if os.path.exists(location):
                os.remove(location)
            if os.path.exists(location / ".wal"):
                os.remove(location / ".wal")
        else:
            raise FileExistsError(f"File already exists: {location}")


def _check_is_raghilda_con(con: duckdb.DuckDBPyConnection):
    tables = con.execute("SHOW TABLES").fetchall()
    tables = [t[0] for t in tables]

    if "metadata" not in tables:
        raise ValueError("Not a valid Raghilda database connection")


def _load_extensions_for_existing_indexes(con: duckdb.DuckDBPyConnection) -> None:
    """Load DuckDB extensions required by any indexes that already exist.

    When reconnecting to a database that has HNSW indexes (from the ``vss``
    extension), the extension must be loaded before any writes to the indexed
    table, otherwise DuckDB raises *"unknown index type 'HNSW'"*.
    """
    rows = con.execute("SELECT sql FROM duckdb_indexes()").fetchall()
    has_hnsw = any("USING HNSW" in (row[0] or "") for row in rows)
    if has_hnsw:
        con.execute("INSTALL vss; LOAD vss;")


def _ensure_bm25_index_state_column(
    con: duckdb.DuckDBPyConnection,
) -> None:
    if "bm25_index_is_current" in _table_columns(con, table="metadata"):
        return
    con.execute(
        "ALTER TABLE metadata ADD COLUMN bm25_index_is_current BOOLEAN DEFAULT FALSE"
    )


def _read_bm25_index_state(con: duckdb.DuckDBPyConnection) -> bool:
    if "bm25_index_is_current" not in _table_columns(con, table="metadata"):
        # NOTE: legacy stores predate explicit BM25 freshness tracking.
        # For backward compatibility we keep trusting any existing FTS index
        # until this release writes the new metadata field. TODO: switch the
        # missing-column case to conservative "stale until rebuilt" behavior
        # in a future breaking release.
        return _has_legacy_bm25_index(con)
    row = con.execute("SELECT bm25_index_is_current FROM metadata").fetchone()
    assert row is not None
    return bool(row[0])


def _has_legacy_bm25_index(con: duckdb.DuckDBPyConnection) -> bool:
    row = con.execute(
        """
        SELECT EXISTS (
            SELECT 1
            FROM duckdb_functions()
            WHERE schema_name = 'fts_main_chunks'
                AND function_name = 'match_bm25'
        )
        """
    ).fetchone()
    assert row is not None
    return bool(row[0])


def _set_bm25_index_state(con: duckdb.DuckDBPyConnection, is_current: bool) -> None:
    _ensure_bm25_index_state_column(con)
    con.execute(
        "UPDATE metadata SET bm25_index_is_current = ?",
        [is_current],
    )


def _validate_required_schema(
    con: duckdb.DuckDBPyConnection,
    *,
    attributes_schema: Mapping[str, AttributeType],
    require_embedding: bool,
) -> None:
    _assert_table_has_columns(
        con,
        table="metadata",
        required_columns={"name", "title", "embed_config", "attributes_schema_json"},
    )
    _assert_table_has_columns(
        con,
        table="documents",
        required_columns={"origin", "text"},
    )
    required_embeddings_columns = {
        "origin",
        "chunk_id",
        "start_index",
        "end_index",
        "char_count",
        "context",
        *attributes_schema.keys(),
    }
    if require_embedding:
        required_embeddings_columns.add("embedding")
    _assert_table_has_columns(
        con,
        table="embeddings",
        required_columns=required_embeddings_columns,
    )


def _assert_table_has_columns(
    con: duckdb.DuckDBPyConnection,
    *,
    table: str,
    required_columns: set[str],
) -> None:
    columns = _table_columns(con, table=table)
    missing_columns = sorted(required_columns - columns)
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(
            f"Invalid DuckDB store schema: table '{table}' missing required columns: {missing}"
        )


def _table_columns(con: duckdb.DuckDBPyConnection, *, table: str) -> set[str]:
    try:
        rows = con.execute(f"PRAGMA table_info('{table}')").fetchall()
    except duckdb.Error as exc:
        raise ValueError(
            f"Invalid DuckDB store schema: missing required table '{table}'"
        ) from exc
    if not rows:
        raise ValueError(
            f"Invalid DuckDB store schema: missing required table '{table}'"
        )
    return {str(row[1]) for row in rows}


def _duckdb_append(
    con: duckdb.DuckDBPyConnection, table: str, rows: Sequence[Mapping[str, Any]]
) -> None:
    if not rows:
        return

    columns = list(rows[0])
    values = [tuple(row[column] for column in columns) for row in rows]
    column_list = ", ".join(_quote_identifier(column) for column in columns)
    placeholders = ", ".join("?" for _ in columns)
    con.executemany(
        f"INSERT INTO {_quote_identifier(table)} ({column_list}) VALUES ({placeholders})",
        values,
    )


def _quote_identifier(identifier: str) -> str:
    """
    Quotes an identifier for use in SQL queries.
    """
    identifier = identifier.replace('"', '""')
    return f'"{identifier}"'


def _vss_method_info(method: VSSMethod) -> tuple[str, str]:
    """
    Returns the duckdb function name and ordering direction given a VSSMethod.
    """
    method_mapping = {
        VSSMethod.COSINE_DISTANCE: ("array_cosine_distance", "ASC"),
        VSSMethod.EUCLIDEAN_DISTANCE: ("array_distance", "ASC"),
        VSSMethod.NEGATIVE_INNER_PRODUCT: ("array_negative_inner_product", "ASC"),
    }

    if method not in method_mapping:
        raise ValueError(f"Unknown method: {method}")

    return method_mapping[method]


def _coerce_index_type(value: IndexType | str) -> IndexType:
    if isinstance(value, IndexType):
        return value
    try:
        return IndexType(value)
    except ValueError as exc:
        allowed = ", ".join(x.value for x in IndexType)
        raise ValueError(
            f"Unknown index type '{value}'. Allowed values: {allowed}"
        ) from exc


def _slice_chunk_text(content: str, *, start_index: int, end_index: int) -> str:
    if start_index < 0 or end_index < start_index or end_index > len(content):
        raise ValueError(
            "Chunk indices must satisfy 0 <= start_index <= end_index <= len(content). "
            f"Got start_index={start_index}, end_index={end_index}, "
            f"len(content)={len(content)}."
        )
    return content[start_index:end_index]


def _validate_chunk_against_document(
    *, document_origin: str, content: str, chunk: Chunk
) -> None:
    _validate_chunk_origin_matches_document_origin(
        document_origin=document_origin,
        chunk=chunk,
    )
    _validate_chunk_text_matches_document_content(
        content=content,
        chunk=chunk,
    )


def _validate_chunk_text_matches_document_content(
    *, content: str, chunk: Chunk
) -> None:
    expected_text = _slice_chunk_text(
        content,
        start_index=chunk.start_index,
        end_index=chunk.end_index,
    )
    if chunk.text != expected_text:
        raise ValueError(
            "Chunk text must match document.content[start_index:end_index]. "
            f"Got chunk.text={chunk.text!r}, expected {expected_text!r} "
            f"for start_index={chunk.start_index}, end_index={chunk.end_index}."
        )


def _validate_chunk_origin_matches_document_origin(
    *, document_origin: str, chunk: Chunk
) -> None:
    if chunk.origin is None:
        return
    if chunk.origin != document_origin:
        raise ValueError(
            "Chunk origin must be None or match document.origin. "
            f"Got chunk.origin={chunk.origin!r}, document.origin={document_origin!r}."
        )
