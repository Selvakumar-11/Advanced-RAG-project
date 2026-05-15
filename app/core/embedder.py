# app/core/embedder.py
# Responsibility: Take Chunks from chunker.py, produce dense vectors using
# BGE-M3 (FlagEmbedding). Also embed a query string at retrieval time.

# ── Data contract ────────────────────────────────────────────────────────────
# Input:  list[Chunk]         (from chunker.py)
# Output: list[EmbeddedChunk]
#
# EmbeddedChunk = {
#     "chunk_id":    str,
#     "text":        str,
#     "filename":    str,
#     "page":        int | None,
#     "chunk_index": int,
#     "dense_vector": list[float],   # BGE-M3 dense embedding (1024-dim)
# }
#
# QueryEmbedding = {
#     "dense_vector": list[float],   # for ChromaDB search
# }
# ─────────────────────────────────────────────────────────────────────────────
from FlagEmbedding import BGEM3FlagModel
from app.core.config import settings

def load_embedding_model():
    """
    Load BGE-M3 model from HuggingFace via FlagEmbedding.
    Called ONCE at app startup and stored in app state — not per request.

    Returns:
        BGEM3FlagModel instance
    """
    model= BGEM3FlagModel(
        settings.embedding_model_name,
        use_fp16=True
    )

    return model

def embed_chunks(chunks: list[dict], model) -> list[dict]:
    """
    Produce dense embeddings for a list of Chunks.
    Runs in batches for memory efficiency.

    Args:
        chunks: list[Chunk] from chunker.py
        model:  loaded BGEM3FlagModel

    Returns:
        list[EmbeddedChunk]
    """
    if not chunks:
        return []
    
    texts = [chunk["text"] for chunk in chunks]
    batches = _batch_texts(texts,batch_size=32)

    all_vectors = []
    
    for batch in batches:
        output = model.encode(
            batch,
            batch_size = len(batch),
            max_length = 256,
        )
        all_vectors.extend(output["dense_vecs"].tolist())

    embedded_chunks = []

    for chunk,vector in zip(chunks,all_vectors):
        embedded_chunk = {**chunk,"dense_vector":vector}
        embedded_chunks.append(embedded_chunk)

    return embedded_chunks


def embed_query(query: str, model) -> dict:
    """
    Embed a single query string for retrieval.

    Args:
        query: rewritten query string
        model: loaded BGEM3FlagModel

    Returns:
        QueryEmbedding dict with "dense_vector" key
    """
    # BGE-M3 query instruction prefix — improves retrieval accuracy
    instruction = "Represent this sentence for searching relevant passages:"
    
    query_with_instruction = instruction + query

    output = model.encode(
        [query_with_instruction],
        batch_size = 1,
        max_length = 256,
    )

    return {
        "dense_vector": output["dense_vecs"][0].tolist()
    }


def _batch_texts(texts: list[str], batch_size: int = 32) -> list[list[str]]:
    """
    Split a list of texts into batches to avoid OOM on large uploads.

    Args:
        texts:      flat list of strings
        batch_size: number of texts per batch (default 32)

    Returns:
        list of batches, each batch is a list[str]
    """
    return [
        texts[i:i+batch_size]
        for i in range(0,len(texts),batch_size)
    ]