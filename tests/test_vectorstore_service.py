"""VectorStore round-trip: add, query, count, and the injectable client."""

from tests.conftest import fake_embed

from app.services.vectorstore_service import VectorStore


def test_add_and_query_roundtrip(store):
    chunks = ["alpha beta gamma", "delta epsilon zeta", "alpha beta gamma"]
    embeddings = fake_embed(chunks)
    added = store.add_chunks(chunks, embeddings, source="doc.pdf", document_id="doc-1")
    assert added == 3

    results = store.query(fake_embed("alpha beta gamma"), top_k=2, document_id="doc-1")
    assert len(results) == 2
    assert results[0]["source"] == "doc.pdf"
    assert "content" in results[0] and "chunk_index" in results[0]


def test_multiple_documents_coexist_and_can_be_filtered(store):
    """Multiple documents coexist in ChromaDB; querying with document_id filters correctly."""
    store.add_chunks(["first document content"], fake_embed(["first document content"]), source="a.pdf", document_id="doc-a")
    store.add_chunks(["second document content"], fake_embed(["second document content"]), source="b.pdf", document_id="doc-b")

    # Total chunks should be 2
    assert store.count_documents() == 2

    # Query without filter returns both
    all_results = store.query(fake_embed("content"), top_k=5)
    assert len(all_results) == 2

    # Query with document_id filter returns only that document's chunks
    doc_a_results = store.query(fake_embed("content"), top_k=5, document_id="doc-a")
    assert len(doc_a_results) == 1
    assert doc_a_results[0]["source"] == "a.pdf"

    doc_b_results = store.query(fake_embed("content"), top_k=5, document_id="doc-b")
    assert len(doc_b_results) == 1
    assert doc_b_results[0]["source"] == "b.pdf"


def test_query_on_empty_store(store):
    assert store.query(fake_embed("anything"), top_k=3) == []
    assert store.has_documents() is False


def test_count_and_has_documents(store):
    assert store.count_documents() == 0
    store.add_chunks(["x"], fake_embed(["x"]), source="c.pdf", document_id="doc-c")
    assert store.count_documents() == 1
    assert store.has_documents() is True


def test_query_unknown_document_id_returns_empty(store):
    """Querying with an unknown document_id returns empty list, no error."""
    store.add_chunks(["real content"], fake_embed(["real content"]), source="a.pdf", document_id="doc-a")

    results = store.query(fake_embed("content"), top_k=5, document_id="unknown-doc-id")
    assert results == []
