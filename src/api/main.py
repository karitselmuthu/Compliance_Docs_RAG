from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.utils.config import settings
from src.utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Compliance_Docs_RAG starting up...")
    settings.ensure_dirs()
    yield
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
