# app/main.py
# FastAPI entry point.
# Loads all heavy models ONCE at startup, stores in app.state.
# Spawns Streamlit as a subprocess on port 8501.

import subprocess
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes     import router
from app.core.config    import settings
from app.core.embedder  import load_embedding_model
from app.core.reranker  import load_reranker_model
from app.core.generator import build_llm_client
from app.core.cache     import get_redis_client
from app.core.indexer   import (
    get_chroma_collection,
    load_bm25_index,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: load all models and connect to services.
    Shutdown: terminate Streamlit subprocess.
    """
    print("=" * 50)
    print("Starting Resume RAG API...")
    print("=" * 50)

    # ── 1. Build Azure OpenAI LLM client ─────────────────────────────────────
    print("[startup] Loading LLM client...")
    app.state.llm_client = build_llm_client()

    # ── 2. Load BGE-M3 embedding model ────────────────────────────────────────
    print("[startup] Loading embedding model (BGE-M3)...")
    app.state.embedding_model = load_embedding_model()

    # ── 3. Load BGE reranker model ────────────────────────────────────────────
    print("[startup] Loading reranker model (BGE-reranker-v2-m3)...")
    app.state.reranker_model = load_reranker_model()

    # ── 4. Connect to Redis ───────────────────────────────────────────────────
    print("[startup] Connecting to Redis...")
    app.state.redis_client = get_redis_client(
        host=settings.redis_host,
        port=settings.redis_port,
    )

    # ── 5. Connect to ChromaDB ────────────────────────────────────────────────
    print("[startup] Connecting to ChromaDB...")
    app.state.chroma_collection = get_chroma_collection(
        persist_dir     = settings.chroma_persist_dir,
        collection_name = settings.chroma_collection_name,
    )

    # ── 6. Load BM25 index from disk (if exists) ──────────────────────────────
    print("[startup] Loading BM25 index...")
    try:
        bm25, all_chunks = load_bm25_index()
        app.state.bm25_index = bm25
        app.state.all_chunks = all_chunks
    except FileNotFoundError:
        print("[startup] No BM25 index found — upload documents to build it.")
        app.state.bm25_index = None
        app.state.all_chunks = []

    # ── 7. Spawn Streamlit subprocess ─────────────────────────────────────────
    print("[startup] Launching Streamlit UI on port 8501...")
    app.state.streamlit_proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            "app/ui/streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "true",
        ]
    )

    print("=" * 50)
    print("RAG API ready at http://localhost:8000")
    print("Streamlit UI at  http://localhost:8501")
    print("API docs at      http://localhost:8000/docs")
    print("=" * 50)

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    print("[shutdown] Terminating Streamlit...")
    if hasattr(app.state, "streamlit_proc") and app.state.streamlit_proc:
        app.state.streamlit_proc.terminate()
        app.state.streamlit_proc.wait()
    print("[shutdown] Done.")


def create_app() -> FastAPI:
    """
    Factory that creates and configures the FastAPI app.
    """
    app = FastAPI(
        title       = "Advanced RAG API",
        description = "Document Q&A powered by BGE-M3, ChromaDB, BM25 and Azure OpenAI",
        version     = "1.0.0",
        lifespan    = lifespan,
    )
    app.include_router(router, prefix="/api")
    return app


app = create_app()