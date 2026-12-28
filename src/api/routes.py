from __future__ import annotations

import traceback
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from src.api.models import (
    ConfigResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StrategiesResponse,
)
from src.embedding.vector_store import query_similar, upsert_chunks
from src.generation.compliance_engine import ComplianceEngine
from src.ingestion import chunking_strategies
from src.ingestion.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_document,
    chunk_document_with_strategy,
)
from src.ingestion.pdf_loader import load_txt
from src.ingestion.preprocessor import preprocess_document
from src.ingestion.validator import ComplianceValidator
from src.utils.config import settings
from src.utils.doc_metadata import CATEGORIES, DocMetadata
from src.utils.logger import logger

router = APIRouter(prefix="/api/v1")

_validator = ComplianceValidator()
_engine = ComplianceEngine()


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    return HealthResponse()


@router.get("/config", response_model=ConfigResponse, tags=["system"])
async def get_config():
    return ConfigResponse(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
        top_k_results=settings.top_k_results,
        similarity_threshold=settings.similarity_threshold,
        hyde_similarity_threshold=settings.hyde_similarity_threshold,
        retrieval_mode=settings.retrieval_mode,
        allowed_categories=CATEGORIES,
        allowed_chunking_strategies=list(chunking_strategies.STRATEGIES),
    )


@router.get("/strategies", response_model=StrategiesResponse, tags=["system"])
async def get_strategies():
    """List every chunking strategy /ingest accepts, with its description and defaults."""
    return StrategiesResponse(strategies=chunking_strategies.STRATEGIES)


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
async def ingest_document(req: IngestRequest):
    """Validate, chunk, embed, and store a compliance .txt document."""
    if req.chunking_strategy and req.chunking_strategy not in chunking_strategies.STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown chunking_strategy '{req.chunking_strategy}'. "
            f"Valid: {', '.join(chunking_strategies.STRATEGIES)}",
        )

    metadata = DocMetadata(
        document_id=req.document_id,
        title=req.document_id,
        category=req.category,
        effective_date=req.effective_date,
        version=req.version,
    )

    meta_result = _validator.validate_metadata(metadata)
    if not meta_result.is_valid:
        raise HTTPException(status_code=400, detail=meta_result.errors)

    # Dedup: skip re-ingesting the same document_id + version
    existing = query_similar(
        req.document_id,
        n_results=1,
        where={"$and": [{"doc_id": req.document_id}, {"version": req.version}]},
    )
    if existing:
        return IngestResponse(
            document_id=req.document_id,
            chunks_created=0,
            skipped=True,
            message="Already ingested at this version",
        )

    try:
        doc = load_txt(req.file_path, req.document_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    content_result = _validator.validate_content("\n".join(p.text for p in doc.pages))
    if not content_result.is_valid:
        raise HTTPException(status_code=400, detail=content_result.errors)

    doc = preprocess_document(doc)
    if req.chunking_strategy:
        chunks = chunk_document_with_strategy(doc, req.chunking_strategy, req.chunk_size, req.chunk_overlap)
    else:
        chunks = chunk_document(doc)
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for chunk in chunks:
        chunk.metadata["ingested_at"] = ingested_at  # freshness, for streaming re-indexing
        chunk.metadata["category"] = req.category
        chunk.metadata["effective_date"] = req.effective_date
        chunk.metadata["version"] = req.version

    try:
        upsert_chunks(chunks)
    except Exception as e:
        logger.error(f"Ingest failed: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Ingest failed: {type(e).__name__}: {e}")

    logger.info(f"Ingested {req.document_id} v{req.version}: {len(chunks)} chunks")
    return IngestResponse(document_id=req.document_id, chunks_created=len(chunks))


@router.post("/query", response_model=QueryResponse, tags=["query"])
async def query_documents(req: QueryRequest):
    """Ask a natural-language question about ingested compliance documents."""
    try:
        result = _engine.query(req.query, doc_id=req.doc_id, top_k=req.top_k, session_id=req.session_id, role=req.role)
        return QueryResponse(
            response=result.response,
            citations=result.citations,
            confidence=result.confidence,
            hallucination_flags=result.hallucination_flags,
            sources=result.sources,
            reflection=result.reflection,
            standalone_query=result.standalone_query,
            external_answer=result.external_answer,
            external_sources=result.external_sources,
            query=req.query,
        )
    except Exception as e:
        logger.error(f"Query failed: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Query failed: {type(e).__name__}: {e}")
