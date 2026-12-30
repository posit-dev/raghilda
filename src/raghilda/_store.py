from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from ._attribute_schema import AttributeFilter
from .chunk import RetrievedChunk
from .document import Document
from .reranker import Reranker

TDocument_co = TypeVar("TDocument_co", bound=Document, covariant=True)
_RECENT_INGEST_ORIGIN_WINDOW = 10_000


def _snapshot_filter(value: Any) -> Any:
    # Even read-only mappings can be live views of mutable filter data.
    if isinstance(value, Mapping):
        return {key: _snapshot_filter(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_filter(item) for item in value]
    return value


@dataclass(frozen=True)
class WriteResult(Generic[TDocument_co]):
    action: Literal["inserted", "replaced", "skipped"]
    document: TDocument_co
    replaced_document: TDocument_co | None = None


@dataclass(frozen=True)
class IngestSummary:
    inserted: int
    replaced: int
    skipped: int


class BaseStore(ABC):
    """Abstract base class for vector stores.

    A store is responsible for storing documents and their embeddings,
    and retrieving relevant chunks based on similarity search.

    Subclasses must implement all abstract methods to provide a concrete
    storage backend:

    - :py:class:`raghilda.store.DuckDBStore`: local storage with embedding and BM25 search.
    - :py:class:`raghilda.store.ChromaDBStore`: local storage using ChromaDB.
    - :py:class:`raghilda.store.OpenAIStore`: hosted storage using OpenAI's Vector Store API.
    """

    @staticmethod
    @abstractmethod
    def connect(*args, **kwargs) -> BaseStore:
        """Connect to an existing store.

        Returns
        -------
        BaseStore
            A connected store instance.
        """

    @staticmethod
    @abstractmethod
    def create(*args, **kwargs) -> BaseStore:
        """Create a new store.

        Returns
        -------
        BaseStore
            A newly created store instance.
        """

    @abstractmethod
    def upsert(
        self,
        document: Document,
        *,
        skip_if_unchanged: bool = True,
    ) -> WriteResult[Document]:
        """Upsert a document into the store.

        Insert or replace a document in the store.

        Parameters
        ----------
        document
            The document to upsert.
        skip_if_unchanged
            If True (default), skip the write when the existing document
            for the same identity key already has identical content and
            chunk metadata. This helps avoid unnecessary embedding work.
        """

    def _ingest_upsert(self, document: Document) -> WriteResult[Document]:
        return self.upsert(document)

    def ingest(
        self,
        documents: Iterable[Any],
        *,
        prepare: Callable[[Any], Document] | None = None,
        max_workers: int = 1,
    ) -> IngestSummary:
        """Prepare and upsert a stream of documents.

        Inputs are consumed lazily and submitted incrementally. After
        ``prepare`` is applied, recent non-empty string origins are checked for
        duplicates as the stream is consumed. Duplicate detection is best
        effort: a duplicate raises ``ValueError`` when encountered, after any
        writes already in flight complete. Interrupting ingestion also waits
        for in-flight writes to finish. No rollback is attempted.

        Returns
        -------
        IngestSummary
            Aggregate counts for inserted, replaced, and skipped documents.
            Call ``upsert()`` directly when per-document ``WriteResult`` values
            are needed.
        """
        assert max_workers >= 1
        stop_event = threading.Event()
        submission_lock = threading.Lock()
        recent_origins: dict[str, None] = {}
        recent_origins_lock = threading.Lock()

        def remember_origin(origin: str | None) -> None:
            if not isinstance(origin, str) or not origin:
                return
            with recent_origins_lock:
                if origin in recent_origins:
                    raise ValueError(f"Duplicate origin during ingest: {origin}")
                recent_origins[origin] = None
                if len(recent_origins) > _RECENT_INGEST_ORIGIN_WINDOW:
                    # dict preserves insertion order, so the first key is the oldest.
                    recent_origins.pop(next(iter(recent_origins)))

        def process_document(item: Any) -> WriteResult[Document]:
            # A new thread can start before submit() registers it for shutdown.
            # Wait for registration before touching the document or the store.
            with submission_lock:
                if stop_event.is_set():
                    raise CancelledError()
            document = prepare(item) if prepare is not None else item
            if stop_event.is_set():
                raise CancelledError()
            remember_origin(document.origin)
            if stop_event.is_set():
                raise CancelledError()
            return self._ingest_upsert(document)

        iterator = iter(documents)
        pending = set()
        inserted = 0
        replaced = 0
        skipped = 0
        exhausted = False
        executor = ThreadPoolExecutor(max_workers=max_workers)

        def submit(item: Any) -> None:
            with submission_lock:
                try:
                    pending.add(executor.submit(process_document, item))
                except BaseException:
                    stop_event.set()
                    raise

        try:
            while not exhausted and len(pending) < max_workers:
                try:
                    document = next(iterator)
                except StopIteration:
                    exhausted = True
                    continue
                submit(document)

            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                results = []
                cancelled_errors = []
                errors = []
                for future in done:
                    try:
                        results.append(future.result())
                    except CancelledError as exc:
                        cancelled_errors.append(exc)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(exc)
                if errors:
                    raise errors[0]
                if cancelled_errors and not stop_event.is_set():
                    raise cancelled_errors[0]
                for result in results:
                    if result.action == "inserted":
                        inserted += 1
                    elif result.action == "replaced":
                        replaced += 1
                    elif result.action == "skipped":
                        skipped += 1
                    else:
                        raise ValueError(f"Unknown write action: {result.action}")

                while not exhausted and len(pending) < max_workers:
                    try:
                        document = next(iterator)
                    except StopIteration:
                        exhausted = True
                        continue
                    submit(document)
        except BaseException:
            # Even on Ctrl+C, finish active writes before a caller can close
            # the connection or retry the import.
            stop_event.set()
            for future in pending:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            raise

        executor.shutdown(wait=True, cancel_futures=False)
        return IngestSummary(
            inserted=inserted,
            replaced=replaced,
            skipped=skipped,
        )

    @abstractmethod
    def retrieve(
        self,
        text: str,
        top_k: int,
        *,
        attributes_filter: AttributeFilter | None = None,
        reranker: Reranker | None = None,
    ) -> Sequence[RetrievedChunk]:
        """Retrieve the most similar chunks to the given text.

        Parameters
        ----------
        text
            The query text to search for.
        top_k
            Maximum number of ranked chunks to select. Merging overlapping
            chunks can reduce the final count.
        attributes_filter
            Filter applied before selecting candidates for ranking.
        reranker
            Optional callable receiving the query and a list of passage texts.
            Return one score per passage in the same order. Higher scores rank first.

        Returns
        -------
        Sequence[RetrievedChunk]
            The most similar chunks, ordered by relevance.
        """

    def as_tool(
        self,
        *,
        top_k: int = 5,
        attributes_filter: AttributeFilter | None = None,
        reranker: Reranker | None = None,
    ) -> Callable[[str], str]:
        """Return a search function that a tool-calling model can use.

        Register the callable with `chat.register_tool(store.as_tool())` in
        chatlas, or call it directly. Only the query is exposed to the model.
        Keep the store open while the tool is in use.

        Parameters
        ----------
        top_k
            Maximum number of chunks to select per call.
        attributes_filter
            Limit retrieval to matching attributes before reranking. The tool
            captures the filter when it is created.
        reranker
            Optional scoring callable passed to `retrieve()`.

        Returns
        -------
        Callable
            A function `search_files(query: str) -> str` returning JSON passages
            with text, context, origin and available source offsets. Origins
            can include absolute file paths.
        """
        scope = _snapshot_filter(attributes_filter)

        def search_files(query: str) -> str:
            """Search indexed documents for relevant passages. Cite their sources.

            Parameters
            ----------
            query
                The question or search terms.
            """
            chunks = self.retrieve(
                query,
                top_k=top_k,
                attributes_filter=scope,
                reranker=reranker,
            )
            passages = []
            for chunk in chunks:
                passage: dict[str, Any] = {
                    "text": chunk.text,
                    "origin": chunk.origin,
                    "context": chunk.context,
                }
                # Hosted results have no source chunk IDs or document offsets.
                if chunk.chunk_ids:
                    passage.update(
                        start_index=chunk.start_index, end_index=chunk.end_index
                    )
                passages.append(passage)
            return json.dumps(passages, ensure_ascii=False)

        return search_files

    @abstractmethod
    def size(self) -> int:
        """Count the number of documents in the store.

        Returns
        -------
        int
            The number of documents (not chunks) in the store.
        """
