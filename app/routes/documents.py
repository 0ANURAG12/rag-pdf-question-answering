"""
Document Management API

Provides endpoints to list, inspect, and delete ingested documents.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional

from app.services import vectorstore_service
from app.logging_config import get_logger

router = APIRouter()

logger = get_logger(__name__)


class DocumentInfo(BaseModel):
    """Metadata for a single ingested document."""
    document_id: str
    filename: str
    chunk_count: int
    # Note: created_at not stored in ChromaDB currently; could be added to metadata


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_chunks: int


class ChunkPreview(BaseModel):
    content: str
    chunk_index: int
    source: str


class DocumentDetailResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    chunks: List[ChunkPreview]


@router.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents():
    """
    List all ingested documents with their chunk counts.
    """
    if not vectorstore_service.has_documents():
        return DocumentListResponse(documents=[], total_chunks=0)

    # Get all documents from ChromaDB
    collection = vectorstore_service._default_store._collection
    all_data = collection.get(include=["metadatas"])

    metadatas = all_data.get("metadatas", [])

    # Group by document_id
    doc_map: dict[str, dict] = {}
    for meta in metadatas:
        doc_id = meta.get("document_id")
        if not doc_id:
            continue
        if doc_id not in doc_map:
            doc_map[doc_id] = {
                "document_id": doc_id,
                "filename": meta.get("source", "unknown"),
                "chunk_count": 0,
            }
        doc_map[doc_id]["chunk_count"] += 1

    documents = [DocumentInfo(**info) for info in doc_map.values()]
    total_chunks = sum(d.chunk_count for d in documents)

    return DocumentListResponse(documents=documents, total_chunks=total_chunks)


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse, tags=["Documents"])
async def get_document(
    document_id: str,
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    limit: int = Query(20, ge=1, le=100, description="Number of chunks to return"),
):
    """
    Get document details and paginated chunk previews.
    """
    if not vectorstore_service.has_documents():
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    # Get all chunks for this document (fetch all, then paginate in Python
    # because ChromaDB's get with where+offset+limit doesn't guarantee order)
    collection = vectorstore_service._default_store._collection
    results = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas"],
    )

    documents = results.get("documents", [])
    metadatas = results.get("metadatas", [])

    if not documents:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    # Sort by chunk_index to ensure consistent ordering
    paired = list(zip(documents, metadatas))
    paired.sort(key=lambda x: x[1].get("chunk_index", 0))

    total_chunks = len(paired)
    paginated = paired[offset:offset + limit]

    filename = metadatas[0].get("source", "unknown") if metadatas else "unknown"

    chunks = [
        ChunkPreview(
            content=doc[:500] + ("..." if len(doc) > 500 else ""),
            chunk_index=meta.get("chunk_index", i),
            source=meta.get("source", filename),
        )
        for i, (doc, meta) in enumerate(paginated)
    ]

    return DocumentDetailResponse(
        document_id=document_id,
        filename=filename,
        chunk_count=total_chunks,
        chunks=chunks,
    )


@router.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str):
    """
    Delete a document and all its chunks from the vector store.
    """
    if not vectorstore_service.has_documents():
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    collection = vectorstore_service._default_store._collection

    # Check if document exists
    existing = collection.get(where={"document_id": document_id}, include=["metadatas"])
    if not existing.get("ids"):
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    # Delete all chunks for this document
    collection.delete(where={"document_id": document_id})

    # Rebuild BM25 index
    from app.services import hybrid_retrieval_service
    hybrid_retrieval_service.rebuild_bm25_index()

    logger.info("document.deleted", extra={"document_id": document_id})

    return {"message": f"Document {document_id} deleted successfully", "chunks_removed": len(existing["ids"])}