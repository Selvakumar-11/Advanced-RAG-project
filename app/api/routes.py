# app/api/routes.py
# All FastAPI endpoints. Thin layer — calls core/* functions, no logic here.

import os
import shutil
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, Request, HTTPException

from app.core.loader    import load_multiple_documents
from app.core.chunker   import split_documents
from app.core.embedder  import embed_chunks, embed_query
from app.core.indexer   import index_chunks, build_bm25_index, save_bm25_index
from app.core.retriever import hybrid_search
from app.core.reranker  import rerank_chunks, compute_confidence_score
from app.core.rewriter  import rewrite_query
from app.core.generator import generate_answer
from app.core.evaluator import evaluate_response
from app.core.cache     import get_cached_response, cache_response, invalidate_all
from app.core.config    import settings

router = APIRouter()


@router.post("/upload")
async def upload_files(request: Request, files: List[UploadFile] = File(...)):
    """
    Accept one or more files, run full ingestion pipeline:
    save → load → chunk → embed → index (ChromaDB + BM25)
    Also invalidates Redis cache so stale answers are cleared.
    """
    # ── Step 1: Save uploaded files to disk ──────────────────────────────────
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for file in files:
        dest = os.path.join(settings.upload_dir, file.filename)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved_paths.append(dest)

    # ── Step 2: Parse files ───────────────────────────────────────────────────
    try:
        parsed_docs = load_multiple_documents(saved_paths)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # ── Step 3: Chunk ─────────────────────────────────────────────────────────
    chunks = split_documents(parsed_docs)

    # ── Step 4: Embed ─────────────────────────────────────────────────────────
    embedded_chunks = embed_chunks(chunks, request.app.state.embedding_model)

    # ── Step 5: Index into ChromaDB ───────────────────────────────────────────
    index_chunks(embedded_chunks, request.app.state.chroma_collection)

    # ── Step 6: Build + save BM25 index ──────────────────────────────────────
    # Combine new chunks with existing ones already in state
    existing_chunks = request.app.state.all_chunks or []
    all_chunks      = existing_chunks + chunks

    bm25, all_chunks = build_bm25_index(all_chunks)
    save_bm25_index(bm25, all_chunks)

    request.app.state.bm25_index  = bm25
    request.app.state.all_chunks  = all_chunks

    # ── Step 7: Invalidate Redis cache ────────────────────────────────────────
    invalidate_all(request.app.state.redis_client)

    return {
        "message":     f"{len(files)} file(s) uploaded and indexed successfully.",
        "filenames":   [f.filename for f in files],
        "chunk_count": len(chunks),
    }


@router.post("/query")
async def query(request: Request, payload: dict):
    """
    Accept a user question, run full query pipeline:
    cache check → rewrite → hybrid search → rerank →
    generate → evaluate → cache → return response.
    """
    raw_query = payload.get("query", "").strip()
    if not raw_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # ── Step 1: Redis cache check ─────────────────────────────────────────────
    cached = get_cached_response(raw_query, request.app.state.redis_client)
    if cached:
        cached["cached"] = True
        return cached

    # ── Step 2: Query rewriting ───────────────────────────────────────────────
    rewritten_query = rewrite_query(raw_query, request.app.state.llm_client)

    # ── Step 3: Embed the rewritten query ─────────────────────────────────────
    query_embedding = embed_query(rewritten_query, request.app.state.embedding_model)

    # ── Step 4: Hybrid search (dense + BM25 → RRF) ───────────────────────────
    if not request.app.state.all_chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Please upload documents first."
        )

    retrieved_chunks = hybrid_search(
        query_embedding  = query_embedding,
        query_text       = rewritten_query,
        collection       = request.app.state.chroma_collection,
        bm25_index       = request.app.state.bm25_index,
        all_chunks       = request.app.state.all_chunks,
        top_k            = settings.retrieval_top_k,
    )

    # ── Step 5: Rerank ────────────────────────────────────────────────────────
    ranked_chunks = rerank_chunks(
        query            = rewritten_query,
        retrieved_chunks = retrieved_chunks,
        model            = request.app.state.reranker_model,
        top_k            = settings.rerank_top_k,
    )

    # ── Step 6: Confidence score ──────────────────────────────────────────────
    confidence = compute_confidence_score(ranked_chunks)

    # ── Step 7: Generate answer ───────────────────────────────────────────────
    generated = generate_answer(rewritten_query, ranked_chunks, request.app.state.llm_client)

    # ── Step 8: Evaluate ──────────────────────────────────────────────────────
    evaluation = evaluate_response(
        query            = rewritten_query,
        answer           = generated["answer"],
        ranked_chunks    = ranked_chunks,
        confidence_score = confidence,
        llm_client       = request.app.state.llm_client,
    )

    # ── Step 9: Build final response ──────────────────────────────────────────
    response = {
        "query":           raw_query,
        "rewritten_query": rewritten_query,
        "answer":          generated["answer"],
        "sources":         generated["sources"],
        "evaluation":      evaluation,
        "cached":          False,
    }

    # ── Step 10: Cache the response ───────────────────────────────────────────
    cache_response(raw_query, response, request.app.state.redis_client, settings.redis_ttl_seconds)

    return response


@router.get("/health")
async def health_check(request: Request):
    """
    Check API, Redis, and ChromaDB are all reachable.
    """
    redis_ok  = False
    chroma_ok = False

    try:
        if request.app.state.redis_client:
            request.app.state.redis_client.ping()
            redis_ok = True
    except Exception:
        pass

    try:
        request.app.state.chroma_collection.count()
        chroma_ok = True
    except Exception:
        pass

    return {
        "status": "ok",
        "redis":  redis_ok,
        "chroma": chroma_ok,
        "chunks_indexed": len(request.app.state.all_chunks or []),
    }


@router.delete("/cache")
async def clear_cache(request: Request):
    """
    Manually flush all cached RAG responses from Redis.
    """
    deleted = invalidate_all(request.app.state.redis_client)
    return {
        "message":      "Cache cleared.",
        "keys_deleted": deleted,
    }