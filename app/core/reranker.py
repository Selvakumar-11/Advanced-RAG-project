# app/core/reranker.py
# Responsibility: Re-score RetrievedChunks from retriever.py using
# BGE-reranker-v2-m3. Returns top-k RankedChunks with reranker scores.
# The reranker scores are also used to compute the confidence score.

from FlagEmbedding import FlagReranker
from app.core.config import settings


# RankedChunk = {
#     "chunk_id":       str,
#     "text":           str,
#     "filename":       str,
#     "page":           int | None,
#     "reranker_score": float,    # 0-1 score from BGE reranker
# }


def load_reranker_model():
    """
    Load BGE-reranker-v2-m3 from HuggingFace via FlagEmbedding.
    Called ONCE at startup, stored in app.state.reranker_model.

    Returns:
        FlagReranker instance
    """
    model = FlagReranker(
        settings.reranker_model_name,   # "BAAI/bge-reranker-v2-m3"
        use_fp16=True,
    )
    return model


def rerank_chunks(
    query: str,
    retrieved_chunks: list[dict],
    model,
    top_k: int,
) -> list[dict]:
    """
    Re-score retrieved chunks against the query and return top-k.

    The reranker takes (query, chunk_text) pairs and scores how relevant
    each chunk is to the query. This is more accurate than vector similarity
    because it does a full cross-attention between query and chunk.

    Args:
        query:            rewritten query string
        retrieved_chunks: list[RetrievedChunk] from retriever.py
        model:            loaded FlagReranker
        top_k:            how many chunks to keep after reranking

    Returns:
        list[RankedChunk] sorted by reranker_score descending, length <= top_k
    """
    if not retrieved_chunks:
        return []

    # Build (query, chunk_text) pairs — reranker scores each pair
    pairs = [[query, chunk["text"]] for chunk in retrieved_chunks]

    # compute_score returns a list of floats, one per pair
    # normalize=True maps raw scores to [0, 1] range via sigmoid
    raw_scores = model.compute_score(pairs, normalize=True)

    # Handle case where only one chunk returns a single float not a list
    if isinstance(raw_scores, float):
        raw_scores = [raw_scores]

    # Attach reranker score to each chunk
    ranked = []
    for chunk, score in zip(retrieved_chunks, raw_scores):
        ranked.append({
            "chunk_id":       chunk["chunk_id"],
            "text":           chunk["text"],
            "filename":       chunk["filename"],
            "page":           chunk["page"],
            "reranker_score": float(score),
        })

    # Sort by reranker score descending and take top_k
    ranked.sort(key=lambda x: x["reranker_score"], reverse=True)

    return ranked[:top_k]


def compute_confidence_score(ranked_chunks: list[dict]) -> float:
    """
    Derive a confidence score (0.0 - 1.0) from reranker output scores.
    Uses the mean of the top-k reranker scores.

    A high confidence means the retrieved chunks are strongly relevant
    to the query. A low confidence means the documents may not contain
    a good answer.

    Args:
        ranked_chunks: list[RankedChunk] after reranking

    Returns:
        float between 0.0 and 1.0
    """
    if not ranked_chunks:
        return 0.0

    scores = [c["reranker_score"] for c in ranked_chunks]
    return round(sum(scores) / len(scores), 4)