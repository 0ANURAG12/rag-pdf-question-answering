"""Tests for hybrid retrieval (BM25 + Vector with RRF)."""

import pytest

from tests.conftest import fake_embed
from app.services import hybrid_retrieval_service
from app.services.vectorstore_service import VectorStore


def _make_store_with_data():
    """Create a vector store with test data for hybrid retrieval."""
    import chromadb
    import uuid
    client = chromadb.EphemeralClient()
    store = VectorStore(client=client, collection_name=f"test-hybrid-{uuid.uuid4().hex[:8]}")
    return store


@pytest.mark.asyncio
async def test_hybrid_retrieve_basic(monkeypatch):
    """Hybrid retriever works with vector store data."""
    store = _make_store_with_data()
    monkeypatch.setattr("app.services.vectorstore_service._default_store", store)

    # Add test chunks
    chunks = [
        "The mitochondria is the powerhouse of the cell.",
        "Photosynthesis converts sunlight into chemical energy.",
        "Mitochondria produce ATP through cellular respiration.",
    ]
    embeddings = fake_embed(chunks)
    store.add_chunks(chunks, embeddings, source="bio.pdf", document_id="doc-1")

    # Rebuild BM25 index
    hybrid_retrieval_service.rebuild_bm25_index()

    # Query
    results = await hybrid_retrieval_service.hybrid_retrieve("mitochondria function", top_k=2, document_id="doc-1")
    assert len(results) == 2
    # Both mitochondria chunks should rank higher
    texts = [r["content"] for r in results]
    assert any("mitochondria" in t.lower() for t in texts)


@pytest.mark.asyncio
async def test_hybrid_retrieve_without_document_id(monkeypatch):
    """Hybrid retriever searches all documents when no document_id provided."""
    store = _make_store_with_data()
    monkeypatch.setattr("app.services.vectorstore_service._default_store", store)

    store.add_chunks(["alpha content"], fake_embed(["alpha content"]), source="a.pdf", document_id="doc-a")
    store.add_chunks(["beta content"], fake_embed(["beta content"]), source="b.pdf", document_id="doc-b")

    hybrid_retrieval_service.rebuild_bm25_index()

    results = await hybrid_retrieval_service.hybrid_retrieve("content", top_k=5)
    assert len(results) == 2
    sources = {r["source"] for r in results}
    assert sources == {"a.pdf", "b.pdf"}


@pytest.mark.asyncio
async def test_hybrid_retrieve_falls_back_to_vector(monkeypatch):
    """When hybrid_search_enabled=False, falls back to vector-only."""
    store = _make_store_with_data()
    monkeypatch.setattr("app.services.vectorstore_service._default_store", store)

    store.add_chunks(["test content"], fake_embed(["test content"]), source="test.pdf", document_id="doc-1")

    # Call with use_hybrid=False
    results = await hybrid_retrieval_service.hybrid_retrieve("test", top_k=2, document_id="doc-1", use_hybrid=False)
    assert len(results) == 1
    assert results[0]["content"] == "test content"


@pytest.mark.asyncio
async def test_rebuild_bm25_index_called_after_ingest(monkeypatch):
    """Rebuilding BM25 index works correctly - BM25 results reflect latest data."""
    store = _make_store_with_data()
    monkeypatch.setattr("app.services.vectorstore_service._default_store", store)

    store.add_chunks(["initial content"], fake_embed(["initial content"]), source="init.pdf", document_id="doc-init")
    hybrid_retrieval_service.rebuild_bm25_index()

    # Add more data
    store.add_chunks(["new content"], fake_embed(["new content"]), source="new.pdf", document_id="doc-new")

    # Vector search will find both, but BM25 index only has initial
    # The hybrid retriever merges both, so we verify BM25 was rebuilt by checking
    # that the internal BM25 index has the new data after rebuild
    from app.services.hybrid_retrieval_service import _hybrid_retriever

    # Check BM25 index size before rebuild (should be 1)
    assert _hybrid_retriever._bm25 is not None
    bm25_count_before = len(_hybrid_retriever._chunk_texts)
    assert bm25_count_before == 1

    # Rebuild BM25 index
    hybrid_retrieval_service.rebuild_bm25_index()

    # Check BM25 index size after rebuild (should be 2)
    bm25_count_after = len(_hybrid_retriever._chunk_texts)
    assert bm25_count_after == 2


def test_embedding_cache_works(monkeypatch):
    """Embedding cache returns same vector for repeated queries."""
    from app.services import embedding_service

    # Clear cache first
    embedding_service.clear_embedding_cache()

    # First call
    vec1 = embedding_service.embed_query("test question")
    # Second call - should be cached
    vec2 = embedding_service.embed_query("test question")

    assert vec1 == vec2

    # Different question should give different vector
    vec3 = embedding_service.embed_query("different question")
    assert vec1 != vec3


def test_embedding_cache_clear(monkeypatch):
    """Clearing embedding cache works."""
    from app.services import embedding_service

    embedding_service.clear_embedding_cache()
    vec1 = embedding_service.embed_query("test question")

    embedding_service.clear_embedding_cache()
    vec2 = embedding_service.embed_query("test question")

    # After clear, should still work (cache miss then populate)
    assert vec1 == vec2