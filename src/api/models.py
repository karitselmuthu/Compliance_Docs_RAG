from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Path to a .txt compliance document", examples=["./data/raw/FEE-407.txt"])
    document_id: str = Field(..., description="Unique document ID", examples=["FEE-407"])
    category: str = Field(..., description="BILLING|OPERATIONS|REGULATORY|PROCEDURE", examples=["BILLING"])
    effective_date: str = Field(..., description="YYYY-MM-DD", examples=["2026-08-11"])
    version: str = Field(..., description="Document version", examples=["1.0"])
    chunking_strategy: Optional[str] = Field(
        None,
        description="One of GET /api/v1/strategies' ids (fixed|recursive|semantic|document|agentic|context|sliding|hierarchical|late|hybrid). Omit for the default header-aware chunker.",
        examples=["hybrid"],
    )
    chunk_size: Optional[int] = Field(None, description="Overrides the strategy's default chunk_size")
    chunk_overlap: Optional[int] = Field(None, description="Overrides the strategy's default chunk_overlap")


class IngestResponse(BaseModel):
    status: str = "success"
    document_id: str
    chunks_created: int
    skipped: bool = False
    message: str = "Document ingested successfully"


class QueryRequest(BaseModel):
    query: str = Field(..., description="Compliance question")
    session_id: Optional[str] = Field(
        None, pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Conversation id: follow-ups are rewritten from this session's history (in-process memory)",
    )
    doc_id: Optional[str] = Field(None, description="Restrict search to a single document")
    top_k: Optional[int] = Field(None, description="Top K chunks to retrieve")
    role: Optional[str] = Field(
        None, pattern=r"^[a-z_]{1,64}$",
        description="RETRIEVAL_MODE=federated: requester role from knowledge/federation.json (unknown = no access)",
    )


class QueryResponse(BaseModel):
    response: str
    citations: list[dict] = []
    confidence: str = "LOW"
    hallucination_flags: list[str] = []
    sources: list[str] = []
    reflection: list[str] = []
    standalone_query: Optional[str] = None
    external_answer: Optional[str] = Field(None, description="Open-domain web answer. NOT company policy.")
    external_sources: list[dict] = []
    query: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    chromadb_ok: bool = True
    embedder_ok: bool = True


class ConfigResponse(BaseModel):
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    llm_model: str
    top_k_results: int
    similarity_threshold: float
    hyde_similarity_threshold: float
    retrieval_mode: str
    allowed_categories: list[str]
    allowed_chunking_strategies: list[str]


class StrategiesResponse(BaseModel):
    strategies: dict[str, dict]
