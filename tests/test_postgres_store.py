import json

import psycopg2
import pytest

from raghilda._embedding import EmbeddingProvider, EmbedInputType
from raghilda._postgres_store import PostgreSQLStore
from raghilda.chunker import MarkdownChunker
from raghilda.document import MarkdownDocument
from raghilda.embedding import register_embedding_provider

POSTGRES_URL = "postgresql://raghilda:raghilda@localhost:5432/raghilda"


@register_embedding_provider("FakeEmbedding")
class FakeEmbedding(EmbeddingProvider):
    def embed(self, x, input_type: EmbedInputType = EmbedInputType.DOCUMENT):
        return [[1.0, 2.0, 3.0]] * len(x)

    def get_config(self):
        return {"type": "FakeEmbedding"}

    @classmethod
    def from_config(cls, config):
        return cls()


@pytest.fixture
def pg_con():
    try:
        con = psycopg2.connect(POSTGRES_URL)
    except psycopg2.OperationalError:
        pytest.skip("PostgreSQL not available at localhost:5432")
    con.autocommit = True
    with con.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS raghilda CASCADE;")
        # Clean up legacy tables from public schema
        cur.execute("DROP TABLE IF EXISTS public.embeddings;")
        cur.execute("DROP TABLE IF EXISTS public.documents;")
        cur.execute("DROP TABLE IF EXISTS public.metadata;")
    con.autocommit = False
    yield con
    con.close()


def test_postgres_from_files_scopes_search_to_an_encoded_origin(tmp_path, pg_con):
    memo = tmp_path / "Alder revision #3.md"
    memo.write_text("Engineering approved the Birch assembly.")
    (tmp_path / "quote.md").write_text("Waiting for engineering approval.")
    store = PostgreSQLStore.from_files(tmp_path, con=pg_con, embed=FakeEmbedding())
    origin = memo.resolve().as_uri()
    tool = store.as_tool(
        attributes_filter={"type": "eq", "key": "origin", "value": origin}
    )
    hits = json.loads(tool("engineering"))
    assert [(hit["origin"], hit["text"]) for hit in hits] == [
        (origin, memo.read_text())
    ]


def test_create_store(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        name="test_store",
        title="Test Store",
    )
    assert store._metadata["name"] == "test_store"
    assert store._metadata["title"] == "Test Store"

    with pg_con.cursor() as cur:
        cur.execute("SELECT name, title, embed_config FROM raghilda.metadata;")
        row = cur.fetchone()
        assert row[0] == "test_store"
        assert row[1] == "Test Store"
        assert '"type": "FakeEmbedding"' in row[2]

        cur.execute("""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'raghilda' AND table_name = 'embeddings'
            ORDER BY ordinal_position;
        """)
        columns = {r[0]: r[1] for r in cur.fetchall()}
        assert "origin" in columns
        assert "chunk_id" in columns
        assert "start_index" in columns
        assert "end_index" in columns
        assert "char_count" in columns
        assert "context" in columns
        assert "embedding" in columns


def test_create_store_with_attributes(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"tenant": str, "priority": int, "score": float, "active": bool},
    )
    assert "tenant" in store._metadata["attributes"]
    assert "priority" in store._metadata["attributes"]

    with pg_con.cursor() as cur:
        cur.execute("""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'raghilda' AND table_name = 'embeddings'
            ORDER BY ordinal_position;
        """)
        columns = {r[0]: r[1] for r in cur.fetchall()}
        assert columns["tenant"] == "character varying"
        assert columns["priority"] == "integer"
        assert columns["score"] == "double precision"
        assert columns["active"] == "boolean"
        assert "embedding" in columns


def test_create_store_with_struct_attribute(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"meta": {"key": str, "value": int}},
    )
    assert "meta" in store._metadata["attributes"]

    with pg_con.cursor() as cur:
        cur.execute("""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'raghilda' AND table_name = 'embeddings' AND column_name = 'meta';
        """)
        row = cur.fetchone()
        assert row is not None
        assert row[1] == "jsonb"


def test_create_store_no_embed(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=None,
    )
    assert store._metadata["name"] == "raghilda_db"

    with pg_con.cursor() as cur:
        cur.execute("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'raghilda' AND table_name = 'embeddings';
        """)
        columns = {r[0] for r in cur.fetchall()}
        assert "embedding" not in columns


def test_create_store_raises_if_exists(pg_con):
    PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    with pytest.raises(ValueError, match="already exists"):
        PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())


def test_create_store_overwrite(pg_con):
    store1 = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding(), name="old_store")
    store1.upsert(_make_chunked_doc(origin="doc1"))
    assert store1.size() == 1

    store2 = PostgreSQLStore.create(
        con=pg_con, embed=FakeEmbedding(), name="new_store", overwrite=True
    )
    assert store2._metadata["name"] == "new_store"
    assert store2.size() == 0


def test_connect_recovers_metadata(pg_con):
    PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        name="my_store",
        title="My Store",
        attributes={"tenant": str, "priority": int},
    )

    store = PostgreSQLStore.connect(pg_con)
    assert store._metadata["name"] == "my_store"
    assert store._metadata["title"] == "My Store"
    assert isinstance(store._metadata["embed"], FakeEmbedding)
    assert "tenant" in store._metadata["attributes"]
    assert "priority" in store._metadata["attributes"]


def test_connect_no_embed(pg_con):
    PostgreSQLStore.create(
        con=pg_con,
        embed=None,
        name="no_embed_store",
    )

    store = PostgreSQLStore.connect(pg_con)
    assert store._metadata["name"] == "no_embed_store"
    assert store._metadata["embed"] is None


def test_connect_no_metadata(pg_con):
    with pytest.raises(ValueError, match="No metadata found"):
        PostgreSQLStore.connect(pg_con)


def _make_chunked_doc(origin="doc1", content="# Hello\n\nThis is a test document."):
    doc = MarkdownDocument(content=content, origin=origin)
    chunker = MarkdownChunker(chunk_size=500)
    return chunker.chunk(doc)


def test_upsert_insert(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc = _make_chunked_doc()
    result = store.upsert(doc)
    assert result.action == "inserted"

    with pg_con.cursor() as cur:
        cur.execute("SELECT origin, text FROM raghilda.documents;")
        row = cur.fetchone()
        assert row[0] == "doc1"
        assert row[1] == doc.content

        cur.execute("SELECT origin, start_index, end_index FROM raghilda.embeddings;")
        rows = cur.fetchall()
        assert len(rows) == len(doc.chunks)


def test_upsert_skip_unchanged(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc = _make_chunked_doc()
    store.upsert(doc)

    result = store.upsert(doc)
    assert result.action == "skipped"


def test_upsert_replace(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc1 = _make_chunked_doc(content="# Hello\n\nOriginal content.")
    store.upsert(doc1)

    doc2 = _make_chunked_doc(content="# Hello\n\nUpdated content.")
    result = store.upsert(doc2)
    assert result.action == "replaced"

    with pg_con.cursor() as cur:
        cur.execute("SELECT text FROM raghilda.documents WHERE origin = %s;", ["doc1"])
        row = cur.fetchone()
        assert row[0] == doc2.content


def test_upsert_with_attributes(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"tenant": str, "priority": int},
    )
    doc = _make_chunked_doc()
    doc.attributes = {"tenant": "acme", "priority": 5}
    result = store.upsert(doc)
    assert result.action == "inserted"

    with pg_con.cursor() as cur:
        cur.execute(
            "SELECT tenant, priority FROM raghilda.embeddings ORDER BY start_index;"
        )
        rows = cur.fetchall()
        assert len(rows) == len(doc.chunks)
        for row in rows:
            assert row[0] == "acme"
            assert row[1] == 5


def test_upsert_with_undeclared_attribute(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"tenant": str},
    )
    doc = _make_chunked_doc()
    doc.attributes = {"tenant": "acme", "unknown": "value"}
    with pytest.raises(ValueError, match="Unknown attribute key 'unknown'"):
        store.upsert(doc)


def test_upsert_with_missing_required_attribute(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"tenant": str},
    )
    doc = _make_chunked_doc()
    with pytest.raises(ValueError, match="Missing required attribute 'tenant'"):
        store.upsert(doc)


def test_upsert_with_wrong_attribute_type(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"priority": int},
    )
    doc = _make_chunked_doc()
    doc.attributes = {"priority": "not_an_int"}
    with pytest.raises(ValueError, match="expected int"):
        store.upsert(doc)


def test_upsert_with_optional_attribute(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"tenant": str | None},
    )
    doc = _make_chunked_doc()
    # No attributes set — should use default None
    result = store.upsert(doc)
    assert result.action == "inserted"

    with pg_con.cursor() as cur:
        cur.execute("SELECT tenant FROM raghilda.embeddings;")
        rows = cur.fetchall()
        for row in rows:
            assert row[0] is None


def test_retrieve_fts(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc1 = _make_chunked_doc(
        origin="python",
        content="# Python\n\nPython is a popular programming language.",
    )
    doc2 = _make_chunked_doc(
        origin="rust",
        content="# Rust\n\nRust is a systems programming language focused on safety.",
    )
    store.upsert(doc1)
    store.upsert(doc2)

    results = store.retrieve_fts("Python", top_k=5)
    assert len(results) >= 1
    assert results[0].origin == "python"
    assert results[0].metrics[0].name == "ts_rank"
    assert results[0].metrics[0].value > 0

    results = store.retrieve_fts("safety", top_k=5)
    assert len(results) >= 1
    assert results[0].origin == "rust"


def test_retrieve_fts_no_match(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc = _make_chunked_doc(content="# Hello\n\nThis is about cooking recipes.")
    store.upsert(doc)

    results = store.retrieve_fts("quantum physics", top_k=5)
    assert len(results) == 0


def test_retrieve_vss(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc1 = _make_chunked_doc(
        origin="python",
        content="# Python\n\nPython is a popular programming language.",
    )
    doc2 = _make_chunked_doc(
        origin="rust",
        content="# Rust\n\nRust is a systems programming language focused on safety.",
    )
    store.upsert(doc1)
    store.upsert(doc2)

    results = store.retrieve_vss("programming", top_k=5)
    assert len(results) >= 1
    assert results[0].metrics[0].name == "cosine_distance"
    assert results[0].metrics[0].value >= 0


def test_retrieve_vss_with_string_query(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc = _make_chunked_doc(content="# Hello\n\nThis is a test document.")
    store.upsert(doc)

    # Query with string — should embed automatically
    results = store.retrieve_vss("test", top_k=3)
    assert len(results) >= 1


def test_retrieve_vss_no_embed_raises(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=None)
    doc = _make_chunked_doc(content="# Hello\n\nThis is a test document.")
    store.upsert(doc)

    with pytest.raises(ValueError, match="No embedding function available"):
        store.retrieve_vss("test", top_k=3)


def test_size(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    assert store.size() == 0

    store.upsert(_make_chunked_doc(origin="doc1"))
    assert store.size() == 1

    store.upsert(_make_chunked_doc(origin="doc2", content="# Other\n\nAnother doc."))
    assert store.size() == 2

    # Replacing a doc shouldn't change the count
    store.upsert(_make_chunked_doc(origin="doc1", content="# Hello\n\nUpdated."))
    assert store.size() == 2


def test_retrieve_combines_vss_and_fts(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=FakeEmbedding())
    doc = _make_chunked_doc(
        content="# Python\n\nPython is a popular programming language.",
    )
    store.upsert(doc)

    results = store.retrieve("Python", top_k=5)
    assert len(results) >= 1
    # Should have metrics from both VSS and FTS
    metric_names = {m.name for r in results for m in r.metrics}
    assert "cosine_distance" in metric_names
    assert "ts_rank" in metric_names
    assert "rrf" in metric_names

    store.upsert(_make_chunked_doc(origin="other", content="Python tutorial"))
    ranked = store.retrieve(
        "Python",
        top_k=1,
        reranker=lambda q, texts: [float("tutorial" in t) for t in texts],
    )
    assert [c.origin for c in ranked] == ["other"]


def test_retrieve_uses_one_document_version_when_embedding_the_query(pg_con):
    class Embedding(FakeEmbedding):
        def embed(self, x, input_type=EmbedInputType.DOCUMENT):
            if input_type == EmbedInputType.QUERY:
                store.upsert(_make_chunked_doc(content="order placed"))
            return super().embed(x, input_type)

    store = PostgreSQLStore.create(con=pg_con, embed=Embedding())
    store.upsert(_make_chunked_doc(content="latch quote is outdated"))
    assert [hit.text for hit in store.retrieve("latch")] == ["order placed"]


def test_missing_embedding_only_receives_keyword_credit(pg_con):
    class Unregistered(FakeEmbedding):
        def get_config(self):
            return {"type": "Unregistered"}

    store = PostgreSQLStore.create(con=pg_con, embed=Unregistered(), vss_index=None)
    store.upsert(_make_chunked_doc(origin="vector", content="fastener"))
    writer = PostgreSQLStore.connect(pg_con)
    writer.upsert(_make_chunked_doc(origin="keyword", content="latch"))

    hits = store.retrieve("latch", top_k=2)
    assert [hit.origin for hit in hits] == ["vector", "keyword"]
    assert [m.name for m in hits[1].metrics] == ["ts_rank", "rrf"]


def test_retrieve_with_attributes_filter(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"tenant": str},
    )
    doc1 = _make_chunked_doc(
        origin="python",
        content="# Python\n\nPython is a popular programming language.",
    )
    doc1.attributes = {"tenant": "docs"}
    doc2 = _make_chunked_doc(
        origin="rust",
        content="# Rust\n\nRust is a systems programming language focused on safety.",
    )
    doc2.attributes = {"tenant": "blog"}
    store.upsert(doc1)
    store.upsert(doc2)

    # FTS with filter
    results = store.retrieve_fts(
        "programming", top_k=5, attributes_filter="tenant = 'docs'"
    )
    assert all(r.origin == "python" for r in results)

    # VSS with filter
    results = store.retrieve_vss(
        "programming", top_k=5, attributes_filter="tenant = 'blog'"
    )
    assert all(r.origin == "rust" for r in results)

    # Combined retrieve with filter
    results = store.retrieve(
        "programming", top_k=5, attributes_filter="tenant = 'docs'"
    )
    assert all(r.origin == "python" for r in results)

    # Dict AST filter
    results = store.retrieve_fts(
        "programming",
        top_k=5,
        attributes_filter={"type": "eq", "key": "tenant", "value": "blog"},
    )
    assert all(r.origin == "rust" for r in results)


def test_retrieve_with_struct_attribute_filter(pg_con):
    store = PostgreSQLStore.create(
        con=pg_con,
        embed=FakeEmbedding(),
        attributes={"meta": {"category": str, "level": int}},
    )
    doc1 = _make_chunked_doc(
        origin="python",
        content="# Python\n\nPython is a popular programming language.",
    )
    doc1.attributes = {"meta": {"category": "tutorial", "level": 1}}
    doc2 = _make_chunked_doc(
        origin="rust",
        content="# Rust\n\nRust is a systems programming language focused on safety.",
    )
    doc2.attributes = {"meta": {"category": "reference", "level": 3}}
    store.upsert(doc1)
    store.upsert(doc2)

    # Filter on nested struct field
    results = store.retrieve_fts(
        "programming", top_k=5, attributes_filter="meta.category = 'tutorial'"
    )
    assert all(r.origin == "python" for r in results)

    results = store.retrieve_vss(
        "programming", top_k=5, attributes_filter="meta.category = 'reference'"
    )
    assert all(r.origin == "rust" for r in results)


def test_retrieve_no_embed_uses_fts_only(pg_con):
    store = PostgreSQLStore.create(con=pg_con, embed=None)
    doc = _make_chunked_doc(
        content="# Python\n\nPython is a popular programming language.",
    )
    store.upsert(doc)

    results = store.retrieve("Python", top_k=5)
    assert len(results) >= 1
    metric_names = {m.name for r in results for m in r.metrics}
    assert "ts_rank" in metric_names
    assert "cosine_distance" not in metric_names
