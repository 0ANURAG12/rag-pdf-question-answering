"""Tests for document management API."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import fake_embed


@pytest.fixture()
def client():
    return TestClient(app)


def _make_pdf(text: str) -> bytes:
    """Build a valid single-page PDF carrying `text` via reportlab."""
    from io import BytesIO
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    c.drawString(72, 720, text)
    c.save()
    return buf.getvalue()


def test_list_documents_empty(client, store, monkeypatch):
    """List documents when none exist."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    resp = client.get("/api/documents")
    assert resp.status_code == 200
    body = resp.json()
    assert body["documents"] == []
    assert body["total_chunks"] == 0


def test_list_documents_with_data(client, store, monkeypatch):
    """List documents after ingesting two PDFs."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    # Add two documents
    store.add_chunks(
        ["First doc chunk 1", "First doc chunk 2"],
        [fake_embed("First doc chunk 1"), fake_embed("First doc chunk 2")],
        source="doc1.pdf",
        document_id="doc-1",
    )
    store.add_chunks(
        ["Second doc chunk 1"],
        [fake_embed("Second doc chunk 1")],
        source="doc2.pdf",
        document_id="doc-2",
    )

    resp = client.get("/api/documents")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["documents"]) == 2
    assert body["total_chunks"] == 3

    doc_ids = {d["document_id"] for d in body["documents"]}
    assert doc_ids == {"doc-1", "doc-2"}

    # Check chunk counts
    doc1 = next(d for d in body["documents"] if d["document_id"] == "doc-1")
    assert doc1["chunk_count"] == 2
    assert doc1["filename"] == "doc1.pdf"


def test_get_document_detail(client, store, monkeypatch):
    """Get document detail with chunk previews."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    store.add_chunks(
        ["First document content about apples.", "First document more content."],
        [fake_embed("First document content about apples."), fake_embed("First document more content.")],
        source="apples.pdf",
        document_id="doc-apples",
    )

    resp = client.get("/api/documents/doc-apples")
    assert resp.status_code == 200
    body = resp.json()
    assert body["document_id"] == "doc-apples"
    assert body["filename"] == "apples.pdf"
    assert body["chunk_count"] == 2
    assert len(body["chunks"]) == 2
    assert body["chunks"][0]["source"] == "apples.pdf"
    assert "apples" in body["chunks"][0]["content"]


def test_get_document_pagination(client, store, monkeypatch):
    """Get document detail with pagination."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    # Add 5 chunks
    chunks = [f"Chunk {i} content" for i in range(5)]
    store.add_chunks(
        chunks,
        [fake_embed(c) for c in chunks],
        source="multi.pdf",
        document_id="doc-multi",
    )

    # First page
    resp = client.get("/api/documents/doc-multi?offset=0&limit=2")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["chunks"]) == 2
    assert body["chunks"][0]["chunk_index"] == 0
    assert body["chunks"][1]["chunk_index"] == 1

    # Second page
    resp = client.get("/api/documents/doc-multi?offset=2&limit=2")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["chunks"]) == 2
    assert body["chunks"][0]["chunk_index"] == 2
    assert body["chunks"][1]["chunk_index"] == 3


def test_get_unknown_document(client, store, monkeypatch):
    """Get unknown document returns 404."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    resp = client.get("/api/documents/unknown-doc")
    assert resp.status_code == 404


def test_delete_document(client, store, monkeypatch):
    """Delete a document and verify it's gone."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    store.add_chunks(
        ["Content to delete"],
        [fake_embed("Content to delete")],
        source="delete.pdf",
        document_id="doc-delete",
    )

    # Verify exists
    resp = client.get("/api/documents/doc-delete")
    assert resp.status_code == 200

    # Delete
    resp = client.delete("/api/documents/doc-delete")
    assert resp.status_code == 200
    assert "deleted successfully" in resp.json()["message"]

    # Verify gone
    resp = client.get("/api/documents/doc-delete")
    assert resp.status_code == 404

    # List should be empty
    resp = client.get("/api/documents")
    assert resp.status_code == 200
    assert resp.json()["documents"] == []


def test_delete_unknown_document(client, store, monkeypatch):
    """Delete unknown document returns 404."""
    import app.services.vectorstore_service as vs
    monkeypatch.setattr(vs, "_default_store", store)

    resp = client.delete("/api/documents/unknown")
    assert resp.status_code == 404


def test_config_validators():
    """Test that config validators work."""
    from app.config import Settings
    import os

    # Valid config
    s = Settings(chunk_size=500, chunk_overlap=50)
    assert s.chunk_size == 500
    assert s.chunk_overlap == 50

    # Invalid: overlap >= size
    try:
        Settings(chunk_size=100, chunk_overlap=100)
        assert False, "Should have raised"
    except Exception as e:
        assert "chunk_overlap must be less than chunk_size" in str(e)

    # Invalid: chunk_strategy
    try:
        Settings(chunk_strategy="invalid")
        assert False, "Should have raised"
    except Exception as e:
        assert "chunk_strategy must be" in str(e)

    # Invalid: semantic_threshold
    try:
        Settings(semantic_threshold=1.5)
        assert False, "Should have raised"
    except Exception as e:
        assert "semantic_threshold must be between 0.0 and 1.0" in str(e)

    # Invalid: log_level
    try:
        Settings(log_level="INVALID")
        assert False, "Should have raised"
    except Exception as e:
        assert "log_level must be one of" in str(e)