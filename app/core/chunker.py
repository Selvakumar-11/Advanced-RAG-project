# app/core/chunker.py
# Responsibility: Take ParsedDocuments from loader.py, split them into
# smaller chunks, return a list of Chunk dicts ready for embedding.

# ── Data contract ────────────────────────────────────────────────────────────
# Input:  list[ParsedDocument]  (from loader.py)
# Output: list[Chunk]
#
# Chunk = {
#     "chunk_id":  str,    # unique id  e.g. uuid4 string
#     "text":      str,    # the chunk text sent to embedder
#     "filename":  str,    # source filename — kept for citations
#     "page":      int | None,
#     "chunk_index": int,  # position of this chunk within its source document
# }
# ─────────────────────────────────────────────────────────────────────────────
from pathlib import Path
import uuid
from app.core.config import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(parsed_docs: list[dict]) -> list[dict]:
    """
    Split a list of ParsedDocuments into Chunks using
    RecursiveCharacterTextSplitter.

    Settings come from config.py (chunk_size, chunk_overlap).

    Args:
        parsed_docs: list[ParsedDocument] from loader.py

    Returns:
        list[Chunk]
    """

    if not parsed_docs:
        raise ValueError("parsed docs is empty. Nothing to split")
    
    all_chunks = []
    
    for parsed_doc in parsed_docs:
        chunks = _split_single_document(parsed_doc)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(
            "No chunks produced - all documents may have been empty !"
        )
    return all_chunks


def _split_single_document(parsed_doc: dict) -> list[dict]:
    """
    Split one ParsedDocument into chunks.
    Attaches source metadata (filename, page, chunk_index) to every chunk.

    Args:
        parsed_doc: single ParsedDocument dict

    Returns:
        list[Chunk]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap = settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    text_chunks = splitter.split_text(parsed_doc["text"])

    chunks = []

    for index,chunk_text in enumerate(text_chunks):
        chunk_text = chunk_text.strip()
        if not chunk_text:
            continue
        chunks.append({
            "chunk_id": _generate_chunk_id(),
            "text":chunk_text,
            "filename":parsed_doc["filename"],
            "page":parsed_doc["page"],
            "chunk_index":index,
        })

    return chunks


def _generate_chunk_id() -> str:
    """
    Generate a unique ID for a chunk using uuid4.

    Returns:
        str  — uuid4 hex string
    """
    return uuid.uuid4().hex