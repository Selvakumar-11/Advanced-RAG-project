# app/core/retriever.py
import numpy as np
from app.core.config import settings


# RetrievedChunk = {
#     "chunk_id":  str,
#     "text":      str,
#     "filename":  str,
#     "page":      int | None,
#     "rrf_score": float,
# }


def hybrid_search(
    query_embedding: dict,
    query_text: str,
    collection,
    bm25_index,
    all_chunks: list[dict],
    top_k: int,
) -> list[dict]:
    """
    Run dense + sparse search and merge with RRF.
    This is the only public function in retriever.py.
    Called from routes.py during query pipeline.

    Args:
        query_embedding: QueryEmbedding dict from embedder.embed_query()
        query_text:      rewritten query string from rewriter.py
        collection:      ChromaDB collection from app.state
        bm25_index:      BM25Okapi instance from app.state
        all_chunks:      chunks list from app.state (for BM25 mapping)
        top_k:           number of results to return after merging

    Returns:
        list[RetrievedChunk] sorted by rrf_score descending
    """
    # Run both searches independently
    # We fetch more than top_k from each so RRF has enough candidates to merge
    fetch_k = min(top_k * 2, len(all_chunks)) if all_chunks else top_k

    dense_results  = _dense_search(query_embedding, collection, top_k=fetch_k)
    sparse_results = _sparse_search(query_text, bm25_index, all_chunks, top_k=fetch_k)

    # Merge with RRF and return top_k
    merged = _reciprocal_rank_fusion(dense_results, sparse_results)

    return merged[:top_k]


def _dense_search(
    query_embedding: dict,
    collection,
    top_k: int,
) -> list[dict]:
    """
    Query ChromaDB with dense vector. Returns top_k by cosine similarity.
    """
    results   = collection.query(
        query_embeddings=[query_embedding["dense_vector"]],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids       = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved = []
    for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
        score    = 1 - distance
        raw_page = meta.get("page", "none")
        page     = None if raw_page == "none" else int(raw_page)
        retrieved.append({
            "chunk_id": chunk_id,
            "text":     text,
            "filename": meta["filename"],
            "page":     page,
            "score":    score,
        })

    return retrieved


def _sparse_search(
    query_text: str,
    bm25_index,
    all_chunks: list[dict],
    top_k: int,
) -> list[dict]:
    """
    Query BM25 index with tokenised query text.
    Returns top_k chunks by BM25 score, zero-score chunks filtered out.
    """
    if not all_chunks:
        return []

    query_tokens = query_text.lower().split()
    scores       = bm25_index.get_scores(query_tokens)
    top_indices  = np.argsort(scores)[-top_k:][::-1]

    retrieved = []
    for idx in top_indices:
        score = float(scores[idx])
        if score == 0.0:
            continue
        chunk = all_chunks[idx]
        retrieved.append({
            "chunk_id": chunk["chunk_id"],
            "text":     chunk["text"],
            "filename": chunk["filename"],
            "page":     chunk["page"],
            "score":    score,
        })

    return retrieved


def _reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = 60,
) -> list[dict]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.
    RRF score = sum of 1/(k + rank) across all lists chunk appears in.
    """
    rrf_scores = {}
    chunk_data = {}

    for rank, result in enumerate(dense_results, start=1):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1 / (k + rank)
        chunk_data[cid] = result

    for rank, result in enumerate(sparse_results, start=1):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1 / (k + rank)
        chunk_data[cid] = result

    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)

    return [
        {
            "chunk_id":  cid,
            "text":      chunk_data[cid]["text"],
            "filename":  chunk_data[cid]["filename"],
            "page":      chunk_data[cid]["page"],
            "rrf_score": rrf_scores[cid],
        }
        for cid in sorted_ids
    ]