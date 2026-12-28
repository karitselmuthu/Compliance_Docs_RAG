from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Literal


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI: one key for both the LLM and embeddings
    openai_api_key: str = ""
    openai_timeout: float = 60.0  # seconds per attempt (SDK default is 600)

    # LLM
    llm_model: str = "gpt-6.3-astra"
    llm_max_tokens: int = 4096  # counts reasoning tokens too
    llm_temperature: float | None = None  # None = model default; some models reject other values

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536

    # Vector Store
    chroma_persist_dir: str = "data/vector_db"
    chroma_collection_name: str = "compliance_docs"

    # Retrieval
    top_k_results: int = 10
    similarity_threshold: float = 0.3
    # HyDE passages score higher against every chunk, so they need a stricter cut-off
    # (tuned in docs/HYDE_EVALUATION.md). Not used when HyDE falls back to the raw query.
    hyde_similarity_threshold: float = 0.45
    # Short questions embed weakly: a correct top match can score below similarity_threshold.
    # If nothing clears it, the best BM25 keyword match is still kept when its dense score is
    # at least this. Raw-query searches only (not HyDE passages).
    lexical_rescue_floor: float = 0.2

    # Open-domain QA: OpenAI web search next to the policies, returned separately (never cited as policy).
    # off | fallback (only when the internal answer is "Not found") | always
    open_domain: Literal["off", "fallback", "always"] = "off"
    open_domain_model: str = ""  # "" = llm_model
    open_domain_reasoning_effort: str | None = None
    open_domain_allowed_domains: str = ""  # comma-separated, e.g. "fca.org.uk,fincen.gov"; "" = any

    # Conversation memory (per session_id, in-process) for contextual rewriting and memory retrieval
    memory_max_turns: int = 5
    memory_max_sessions: int = 1000

    # Self-reflective loop (src/generation/self_rag.py): assess evidence, refine the query once,
    # verify claims and regenerate once. Off by default; costs up to 4 extra fast-model calls.
    self_rag: bool = False
    reflection_model: str = "gpt-6-luna"
    reflection_reasoning_effort: str | None = "none"
    reflection_max_tokens: int = 400

    # HyDE passage generation: a small fast model is enough, since the passage is only embedded
    # (never shown or cited). gpt-6-luna at effort "none" cut p50 from ~6.0 s to ~1.6 s.
    hyde_model: str = "gpt-6-luna"
    hyde_reasoning_effort: str | None = "none"  # None = model default
    hyde_max_tokens: int = 300  # passage is 80-150 words
    # "standard" embeds the query; "hyde" embeds an LLM-written hypothetical passage
    retrieval_mode: Literal["standard", "hyde", "adaptive", "multi_step", "hybrid", "agentic", "federated"] = "standard"
    # federated mode: per-owner collections, searched only where the request role is allowed (default deny)
    federation_config_path: str = "knowledge/federation.json"
    # agentic mode: LLM planner picks retrieval tools; at most this many tool rounds per question
    agent_max_steps: int = 4
    # hybrid mode: dense top-k + BM25 top-k candidates, ordered by weighted reciprocal rank fusion
    hybrid_dense_weight: float = 0.7  # BM25 gets 1 - this
    hybrid_rrf_k: int = 60
    # multi_step mode: decompose multi-part questions into at most this many sub-questions,
    # each retrieved with multi_step_base_mode (never multi_step itself, so no recursion)
    multi_step_max_subquestions: int = 3
    multi_step_base_mode: Literal["standard", "hyde", "adaptive"] = "standard"
    # Graph RAG: after retrieval, add up to graph_max_neighbors related policies (references or shared
    # named entities) within graph_hops, if their dense score clears lexical_rescue_floor
    graph_expansion: bool = False
    graph_hops: int = 1
    graph_max_neighbors: int = 2

    # Knowledge-enhanced retrieval: append curated policy vocabulary for glossary terms the
    # question uses (search text only; never shown to the answer model)
    knowledge_expansion: bool = False
    knowledge_glossary_path: str = "knowledge/compliance_glossary.json"
    # adaptive mode: keep the cheap standard result when its top score reaches this,
    # otherwise escalate the query to HyDE (see docs/HYDE_EVALUATION.md, "Adaptive router")
    adaptive_confidence: float = 0.45

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # Streaming RAG: watch raw_pdf_dir and re-index added/changed/removed .txt files
    streaming_watch: bool = False  # start the watcher inside the API process
    streaming_interval_seconds: float = 10.0
    streaming_default_category: str = "OPERATIONS"  # when a file has no "Category:" header line

    # Data Paths
    raw_pdf_dir: str = "data/raw"
    processed_dir: str = "data/processed"

    def ensure_dirs(self) -> None:
        for path in [self.raw_pdf_dir, self.processed_dir, self.chroma_persist_dir]:
            Path(path).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
