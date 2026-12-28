from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src.api.routes import router
from src.utils.config import settings
from src.utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Compliance_Docs_RAG starting up...")
    settings.ensure_dirs()
    watcher_stop = None
    if settings.streaming_watch:
        from src.ingestion.watcher import start_background
        _, watcher_stop = start_background()
        logger.info(f"Streaming: watching {settings.raw_pdf_dir} every {settings.streaming_interval_seconds}s")
    yield
    if watcher_stop:
        watcher_stop.set()
    logger.info("Compliance_Docs_RAG shutting down.")


app = FastAPI(
    title="Compliance_Docs_RAG",
    description="Local-first compliance document RAG system with source citations and hallucination guardrails.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS open for local Langflow integration (localhost:7860 calling localhost:8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

_CHAT_PAGE = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def chat_ui():
    """Browser chat UI over /api/v1/query."""
    return FileResponse(_CHAT_PAGE)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
