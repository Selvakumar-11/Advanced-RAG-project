# app/core/indexer.py
import pickle
from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from app.core.config import settings


BM25_INDEX_PATH = "./data/bm25_index.pkl"


def get_chroma_collection(persist_dir: str, collection_name: str):
    """
    Connect to (or create) a ChromaDB persistent collection.
    Called once at startup, stored in app.state.chroma_collection.
    """
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
    )
    return collection


def index_chunks(embedded_chunks: list[dict], collection) -> None:
    """
    Insert EmbeddedChunks into ChromaDB collection.
    Skips chunks whose chunk_id already exists (idempotent).
    """
    if not embedded_chunks:
        return

    existing     = collection.get(ids=[c["chunk_id"] for c in embedded_chunks])
    existing_ids = set(existing["ids"])
    new_chunks   = [c for c in embedded_chunks if c["chunk_id"] not in existing_ids]

    if not new_chunks:
        print("[indexer] All chunks already indexed — skipping.")
        return

    ids        = [c["chunk_id"]     for c in new_chunks]
    embeddings = [c["dense_vector"] for c in new_chunks]
    documents  = [c["text"]         for c in new_chunks]
    metadatas  = [
        {
            "filename":    c["filename"],
            "page":        str(c["page"]) if c["page"] is not None else "none",
            "chunk_index": str(c["chunk_index"]),
        }
        for c in new_chunks
    ]

    batch_size = 100
    for i in range(0, len(new_chunks), batch_size):
        collection.add(
            ids        = ids[i : i + batch_size],
            embeddings = embeddings[i : i + batch_size],
            documents  = documents[i : i + batch_size],
            metadatas  = metadatas[i : i + batch_size],
        )

    print(f"[indexer] Indexed {len(new_chunks)} new chunks into ChromaDB.")


def build_bm25_index(chunks: list[dict]) -> tuple:
    """
    Build a BM25Okapi index from chunk texts.
    Returns (BM25Okapi, chunks) — order must stay in sync.
    """
    if not chunks:
        raise ValueError("Cannot build BM25 index from empty chunks list.")

    tokenised_corpus = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenised_corpus)
    print(f"[indexer] BM25 index built from {len(chunks)} chunks.")
    return bm25, chunks


def save_bm25_index(bm25_index, all_chunks: list[dict], path: str = BM25_INDEX_PATH) -> None:
    """
    Pickle both the BM25 index AND the chunks list to disk together.
    Both must be saved together because BM25 uses integer positions
    that only make sense alongside the original chunks list.

    Args:
        bm25_index:  BM25Okapi instance from build_bm25_index()
        all_chunks:  the same chunks list returned by build_bm25_index()
        path:        file path to save to (default BM25_INDEX_PATH)
    """
    # Create parent directory if it doesn't exist
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "bm25":   bm25_index,
        "chunks": all_chunks,
    }

    with open(path, "wb") as f:
        pickle.dump(payload, f)

    print(f"[indexer] BM25 index saved to {path} ({len(all_chunks)} chunks).")


def load_bm25_index(path: str = BM25_INDEX_PATH) -> tuple:
    """
    Load the BM25 index and chunks list from disk.
    Called at startup to restore state after a container restart.

    Args:
        path: file path to load from (default BM25_INDEX_PATH)

    Returns:
        tuple (BM25Okapi, list[dict] chunks)

    Raises:
        FileNotFoundError — if no saved index exists yet
                            (first run before any uploads)
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No BM25 index found at '{path}'. "
            f"Upload documents first to build the index."
        )

    with open(path, "rb") as f:
        payload = pickle.load(f)

    bm25   = payload["bm25"]
    chunks = payload["chunks"]

    print(f"[indexer] BM25 index loaded from {path} ({len(chunks)} chunks).")
    return bm25, chunks