"""End-to-end query flow through the FastAPI TestClient, fully mocked."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import fake_embed


@pytest.fixture()
def client():
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_query_returns_answer_and_sources(client, store, monkeypatch):
    import app.services.vectorstore_service as vs

    monkeypatch.setattr(vs, "_default_store", store)
    store.add_chunks(
        ["The sky is blue.", "Grass is green."],
        [fake_embed("The sky is blue."), fake_embed("Grass is green.")],
        source="nature.pdf",
        document_id="doc-123",
    )

    resp = client.post("/api/query", json={"question": "What color is the sky?", "document_id": "doc-123"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "mock answer"
    assert len(body["sources"]) >= 1
    assert body["sources"][0]["source"] == "nature.pdf"


def test_query_rejects_empty_question(client):
    assert client.post("/api/query", json={"question": ""}).status_code == 422


def test_query_rejects_overlong_question(client):
    assert client.post("/api/query", json={"question": "x" * 2001}).status_code == 422


def test_query_rejects_bad_top_k(client):
    assert client.post("/api/query", json={"question": "hi", "top_k": 99}).status_code == 422


def test_ingest_rejects_non_pdf(client):
    resp = client.post("/api/ingest", files={"file": ("x.txt", b"hello", "text/plain")})
    assert resp.status_code == 400


def test_ingest_rejects_bad_magic_bytes(client):
    resp = client.post("/api/ingest", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert resp.status_code == 400


def test_ingest_returns_document_id(client):
    """POST /api/ingest returns a document_id that can be used for filtering."""
    # Create a minimal valid PDF using reportlab
    from io import BytesIO
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    c.drawString(72, 720, "Test document content")
    c.save()
    pdf_bytes = buf.getvalue()

    resp = client.post("/api/ingest", files={"file": ("test.pdf", pdf_bytes, "application/pdf")})
    assert resp.status_code == 200
    body = resp.json()
    assert "job_id" in body
    assert "document_id" in body
    assert body["document_id"]  # non-empty UUID
    assert body["filename"] == "test.pdf"
    assert body["status"] == "pending"


def test_query_without_document_id_searches_all(client, store, monkeypatch):
    """Query without document_id returns results from all documents."""
    import app.services.vectorstore_service as vs

    monkeypatch.setattr(vs, "_default_store", store)
    store.add_chunks(
        ["Alpha content about apples."],
        [fake_embed("Alpha content about apples.")],
        source="alpha.pdf",
        document_id="doc-alpha",
    )
    store.add_chunks(
        ["Beta content about bananas."],
        [fake_embed("Beta content about bananas.")],
        source="beta.pdf",
        document_id="doc-beta",
    )

    # Query without document_id should search both
    resp = client.post("/api/query", json={"question": "fruit"})
    assert resp.status_code == 200
    body = resp.json()
    # Should get results (mock answer)
    assert body["answer"] == "mock answer"
    assert len(body["sources"]) >= 1


def test_query_with_document_id_filters_correctly(client, store, monkeypatch):
    """Query with document_id returns only that document's chunks."""
    import app.services.vectorstore_service as vs

    monkeypatch.setattr(vs, "_default_store", store)
    store.add_chunks(
        ["Alpha document about apples."],
        [fake_embed("Alpha document about apples.")],
        source="alpha.pdf",
        document_id="doc-alpha",
    )
    store.add_chunks(
        ["Beta document about bananas."],
        [fake_embed("Beta document about bananas.")],
        source="beta.pdf",
        document_id="doc-beta",
    )

    # Query only doc-alpha
    resp = client.post("/api/query", json={"question": "fruit", "document_id": "doc-alpha"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "mock answer"
    # All returned sources should be from alpha.pdf
    for src in body["sources"]:
        assert src["source"] == "alpha.pdf"

    # Query only doc-beta
    resp = client.post("/api/query", json={"question": "fruit", "document_id": "doc-beta"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "mock answer"
    for src in body["sources"]:
        assert src["source"] == "beta.pdf"


def test_query_unknown_document_id_returns_empty_sources(client, store, monkeypatch):
    """Query with unknown document_id returns empty sources (not an error)."""
    import app.services.vectorstore_service as vs

    monkeypatch.setattr(vs, "_default_store", store)
    store.add_chunks(
        ["Real document content."],
        [fake_embed("Real document content.")],
        source="real.pdf",
        document_id="doc-real",
    )

    resp = client.post("/api/query", json={"question": "anything", "document_id": "unknown-doc-id"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "mock answer"
    # Should have empty sources since no chunks match the unknown document_id
    assert body["sources"] == []
