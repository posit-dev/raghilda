import inspect
import json
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import pytest

from raghilda.document import MarkdownDocument
from raghilda.store import DuckDBStore, OpenAIStore


def test_from_files_indexes_local_documents_and_reopens(tmp_path):
    folder = tmp_path / "purchasing"
    folder.mkdir()
    memo = folder / "Alder revision #3.md"
    memo.write_text("Birch is approved. Alder still needs testing.")
    (folder / "quote.TXT").write_text("Shipping from Leeds.")
    (folder / "settings.env").write_text("This file should be ignored.")

    db = tmp_path / "buyers.duckdb"
    store = DuckDBStore.from_files([folder, memo], location=db)
    assert isinstance(store, DuckDBStore)
    assert store.size() == 2
    assert store.retrieve("Leeds")[0].text == "Shipping from Leeds."
    store.con.close()

    with pytest.raises(FileExistsError):
        DuckDBStore.from_files(folder, location=db)

    store = DuckDBStore.connect(db, read_only=True)
    tool = store.as_tool()
    assert list(inspect.signature(tool).parameters) == ["query"]
    assert json.loads(tool("unmatched")) == []
    assert json.loads(tool("Alder")) == [
        {
            "origin": memo.resolve().as_uri(),
            "text": memo.read_text(),
            "context": None,
            "start_index": 0,
            "end_index": len(memo.read_text()),
        }
    ]
    store.con.close()


def test_from_files_requires_a_matching_file_before_creation(tmp_path):
    db = tmp_path / "buyers.duckdb"
    with pytest.raises(ValueError, match="No .*files"):
        DuckDBStore.from_files(tmp_path, location=db)
    assert not db.exists()


def test_as_tool_scopes_candidates_before_reranking(tmp_path):
    for kind, text in [
        ("quotes", "Latches are available."),
        ("orders", "Latches reserved."),
        ("orders", "Latches shipped."),
    ]:
        folder = tmp_path / kind
        folder.mkdir(exist_ok=True)
        (folder / f"{text}.md").write_text(text)

    store = DuckDBStore.from_files(
        tmp_path,
        attributes={"kind": str},
        file_attributes=lambda path: {"kind": path.parent.name},
    )

    def score(query: str, texts: list[str]) -> list[float]:
        assert query == "latches"
        assert sorted(texts) == ["Latches reserved.", "Latches shipped."]
        return [float("shipped" in text) for text in texts]

    kinds = ["orders"]
    scope = MappingProxyType({"type": "in", "key": "kind", "value": kinds})
    orders = store.as_tool(top_k=1, attributes_filter=scope, reranker=score)
    kinds[0] = "quotes"
    quotes = store.as_tool(attributes_filter=scope)
    assert [h["text"] for h in json.loads(orders("latches"))] == ["Latches shipped."]
    assert [h["text"] for h in json.loads(quotes("latches"))] == [
        "Latches are available."
    ]
    store.con.close()


@pytest.fixture
def openai_client(monkeypatch):
    client = Mock()
    client.vector_stores.create.return_value.id = "vs_123"
    files = client.vector_stores.files
    files.list.return_value = SimpleNamespace(data=[], has_next_page=lambda: False)
    files.upload_and_poll.return_value = SimpleNamespace(
        id="file_1", status="completed"
    )
    monkeypatch.setattr("openai.Client", lambda **kwargs: client)
    return client


def test_openai_from_files_inserts_each_origin_once_without_listing(
    openai_client, tmp_path
):
    memo = tmp_path / "memo.md"
    memo.write_text("Birch only.")
    (tmp_path / "quote.txt").write_text("Forty latches.")
    files = openai_client.vector_stores.files

    store = OpenAIStore.from_files(
        [tmp_path, memo],
        name="buyers",
        attributes={"kind": str},
        file_attributes=lambda path: {"kind": path.stem},
    )
    files.list.assert_not_called()
    uploads = files.upload_and_poll.call_args_list
    assert [call.kwargs["attributes"]["kind"] for call in uploads] == ["memo", "quote"]

    # An ordinary refresh must recognize the document from the initial import.
    files.list.return_value.data = [
        SimpleNamespace(
            id="memo", status="completed", attributes=uploads[0].kwargs["attributes"]
        )
    ]
    openai_client.files.content.return_value.content = memo.read_bytes()
    doc = MarkdownDocument(
        origin=memo.resolve().as_uri(),
        content=memo.read_text(),
        attributes={"kind": "memo"},
    )
    assert store.upsert(doc).action == "skipped"
    assert files.upload_and_poll.call_count == 2


def test_openai_from_files_reports_indexing_failure_and_allows_retry(
    openai_client, tmp_path
):
    memo = tmp_path / "memo.md"
    memo.write_text("Engineering approval.")
    files = openai_client.vector_stores.files
    failed = SimpleNamespace(
        id="file_1", status="failed", last_error=SimpleNamespace(message="Invalid file")
    )
    files.upload_and_poll.return_value = failed
    with pytest.raises(RuntimeError, match="Invalid file") as error:
        OpenAIStore.from_files(memo, name="buyers")
    assert "vs_123" in error.value.__notes__[0]

    failed.attributes = files.upload_and_poll.call_args.kwargs["attributes"]
    files.list.return_value.data = [failed]
    files.upload_and_poll.return_value = SimpleNamespace(
        id="file_2", status="completed"
    )
    store = OpenAIStore(client=openai_client, store_id="vs_123")
    result = store.upsert(
        MarkdownDocument(origin=memo.resolve().as_uri(), content=memo.read_text())
    )
    assert result.action == "inserted"
    assert result.replaced_document is None
    files.delete.assert_called_once_with(file_id=failed.id, vector_store_id="vs_123")


def test_openai_from_files_identifies_store_on_interrupt(openai_client, tmp_path):
    memo = tmp_path / "memo.md"
    memo.write_text("Birch only.")
    interrupt = KeyboardInterrupt()
    openai_client.vector_stores.files.upload_and_poll.side_effect = interrupt
    with pytest.raises(KeyboardInterrupt) as error:
        OpenAIStore.from_files(memo, name="buyers")
    assert error.value is interrupt
    assert "vs_123" in error.value.__notes__[0]


def test_openai_from_files_checks_encoded_origin_before_upload(openai_client, tmp_path):
    memo = tmp_path / ("件" * 56 + ".md")
    memo.write_text("Birch only.")
    with pytest.raises(ValueError, match="512") as error:
        OpenAIStore.from_files(memo, name="buyers")
    assert memo.resolve().as_uri() in str(error.value)
    openai_client.vector_stores.files.upload_and_poll.assert_not_called()


@pytest.mark.parametrize("key, value", [("k" * 65, "memo"), ("kind", "x" * 513)])
def test_openai_from_files_checks_attributes_before_upload(
    openai_client, tmp_path, key: str, value: str
):
    memo = tmp_path / "memo.md"
    memo.write_text("Birch only.")
    with pytest.raises(ValueError, match=key):
        OpenAIStore.from_files(
            memo,
            name="buyers",
            attributes={key: str},
            file_attributes=lambda path: {key: value},
        )
    openai_client.vector_stores.files.upload_and_poll.assert_not_called()


def test_openai_from_files_uploads_whole_document_and_omits_offsets(
    openai_client, tmp_path
):
    memo = tmp_path / "memo.md"
    memo.write_text("Engineering confirms the Birch assembly.")
    files = openai_client.vector_stores.files

    store = OpenAIStore.from_files(memo, name="buyers")
    files.upload_and_poll.assert_called_once()
    upload = files.upload_and_poll.call_args.kwargs
    assert upload["file"][1] == memo.read_bytes()
    openai_client.vector_stores.search.return_value.data = [
        SimpleNamespace(
            content=[SimpleNamespace(text="Birch")],
            score=0.9,
            attributes=upload["attributes"],
        )
    ]
    assert json.loads(store.as_tool()("assembly")) == [
        {"origin": memo.resolve().as_uri(), "text": "Birch", "context": None}
    ]
