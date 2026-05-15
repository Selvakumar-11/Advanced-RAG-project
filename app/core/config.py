# app/core/config.py
# Central config — all env vars loaded here once, imported everywhere else.
#
# Azure OpenAI is accessed via a corporate API gateway that requires
# extra headers (x-service-line, x-brand, x-project, Ocp-Apim-Subscription-Key).
# The LLM client is built in generator.py using AzureChatOpenAI with
# default_headers populated from these settings.

from pydantic_settings import BaseSettings


class Settings(BaseSettings):

    # ── Azure OpenAI (corporate gateway) ────────────────────────────────────
    api_key: str                          # Ocp-Apim-Subscription-Key
    end_point: str                        # Azure OpenAI endpoint URL
    deployment_id: str                    # e.g. "GPT4o128k"
    api_version: str                      # e.g. "2024-02-01"
    header_api_version: str               # api-version header value

    # Corporate gateway identity headers
    service_line: str
    brand: str
    project: str

    # Model name used in AzureChatOpenAI(model=...)
    model_name: str = "GPT4o128k"

    # ── Embeddings + Reranker (run locally, no API needed) ──────────────────
    embedding_model_name: str = "BAAI/bge-m3"
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = 256
    chunk_overlap: int = 32
      
    # ── Retrieval ────────────────────────────────────────────────────────────
    retrieval_top_k: int = 10       # chunks returned by hybrid search
    rerank_top_k: int = 2         # chunks kept after reranking

    # ── Redis ────────────────────────────────────────────────────────────────
    redis_enabled: bool = False     # False locally (no Redis needed), True in Docker
    redis_host: str = "localhost"   # override to "resume_rag_redis" in Docker
    redis_port: int = 6379
    redis_ttl_seconds: int = 3600

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "resume_chunks"

    # ── File upload ──────────────────────────────────────────────────────────
    upload_dir: str = "./data/uploads"
    allowed_extensions: list[str] = ["pdf", "docx", "txt"]

    # ── Evaluation thresholds ────────────────────────────────────────────────
    confidence_threshold: float = 0.70
    faithfulness_threshold: float = 0.70

    class Config:
        env_file = ".env"


settings = Settings()