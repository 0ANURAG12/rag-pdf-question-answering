"""
POST /api/query

Accepts a question and runs it through the full retrieval-generation
pipeline: retrieve relevant chunks -> build prompt -> ask Ollama ->
extract citations -> return the answer with the chunks that supported it.
"""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.config import settings
from app.logging_config import get_logger
from app.schemas import QueryRequest, QueryResponse, SourceChunk
from app.services import retrieval_service, hybrid_retrieval_service, prompt_service, llm_service, citation_service

router = APIRouter()

logger = get_logger(__name__)

_NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."


def _get_retriever():
    """Return the appropriate retriever based on config."""
    if settings.hybrid_search_enabled:
        return hybrid_retrieval_service
    return retrieval_service


@router.post("/query", response_model=QueryResponse)
async def ask_question(payload: QueryRequest):
    logger.info(
        "query.start",
        extra={
            "question_length": len(payload.question),
            "top_k": payload.top_k or settings.top_k,
            "document_id": payload.document_id,
            "hybrid": settings.hybrid_search_enabled,
        },
    )

    retriever = _get_retriever()
    chunks = await retriever.retrieve(
        payload.question,
        top_k=payload.top_k,
        document_id=payload.document_id,
        use_hybrid=settings.hybrid_search_enabled,
    )
    prompt = prompt_service.build_prompt(payload.question, chunks)
    answer = await llm_service.generate_answer(prompt)

    # If LLM indicates no relevant information was found, return empty sources
    if answer.strip() == _NOT_FOUND_MESSAGE:
        sources = []
        citations = []
    else:
        marked = citation_service.mark_cited_sources(answer, chunks)
        sources = [
            SourceChunk(
                content=chunk["content"],
                source=chunk["source"],
                chunk_index=chunk["chunk_index"],
                distance=chunk.get("distance"),
                cited=chunk.get("cited"),
            )
            for chunk in marked
        ]
        # Citations: only the sources that actually contributed to the answer.
        citations = [
            SourceChunk(
                content=chunk["content"],
                source=chunk["source"],
                chunk_index=chunk["chunk_index"],
                distance=chunk.get("distance"),
                cited=True,
            )
            for chunk in citation_service.filter_cited(marked)
        ]

    logger.info(
        "query.end",
        extra={
            "answer_length": len(answer),
            "sources_returned": len(sources),
            "citations_returned": len(citations),
        },
    )

    return QueryResponse(answer=answer, sources=sources, citations=citations)


@router.post("/query/stream")
async def ask_question_stream(payload: QueryRequest):
    """
    Streaming version of /api/query.
    Returns a text/event-stream where each chunk is a token.
    Final event includes sources and citations as JSON.
    """
    logger.info(
        "query.stream.start",
        extra={
            "question_length": len(payload.question),
            "top_k": payload.top_k or settings.top_k,
            "document_id": payload.document_id,
            "hybrid": settings.hybrid_search_enabled,
        },
    )

    retriever = _get_retriever()
    chunks = await retriever.retrieve(
        payload.question,
        top_k=payload.top_k,
        document_id=payload.document_id,
        use_hybrid=settings.hybrid_search_enabled,
    )
    prompt = prompt_service.build_prompt(payload.question, chunks)

    async def token_generator():
        full_answer = ""
        try:
            async for token in llm_service.generate_answer_stream(prompt):
                full_answer += token
                yield f"data: {token}\n\n"
        except Exception as exc:
            logger.error("query.stream.error", extra={"error": str(exc)})
            yield f"data: [ERROR] {exc}\n\n"
            return

        # If LLM indicates no relevant information was found, return empty sources
        if full_answer.strip() == _NOT_FOUND_MESSAGE:
            sources = []
            citations = []
        else:
            marked = citation_service.mark_cited_sources(full_answer, chunks)
            sources = [
                SourceChunk(
                    content=chunk["content"],
                    source=chunk["source"],
                    chunk_index=chunk["chunk_index"],
                    distance=chunk.get("distance"),
                    cited=chunk.get("cited"),
                )
                for chunk in marked
            ]
            citations = [
                SourceChunk(
                    content=chunk["content"],
                    source=chunk["source"],
                    chunk_index=chunk["chunk_index"],
                    distance=chunk.get("distance"),
                    cited=True,
                )
                for chunk in citation_service.filter_cited(marked)
            ]

        # Send final event with sources and citations
        import json
        final_event = {
            "type": "done",
            "sources": [s.model_dump() for s in sources],
            "citations": [c.model_dump() for c in citations],
        }
        yield f"data: {json.dumps(final_event)}\n\n"

        logger.info(
            "query.stream.end",
            extra={
                "answer_length": len(full_answer),
                "sources_returned": len(sources),
                "citations_returned": len(citations),
            },
        )

    return StreamingResponse(token_generator(), media_type="text/event-stream")
