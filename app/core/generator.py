# app/core/generator.py
# Responsibility: Build the final prompt from ranked chunks + query,
# call Azure OpenAI via AzureChatOpenAI with corporate gateway headers,
# return the answer + source references.

import os
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import settings


# GeneratedResponse = {
#     "answer":  str,
#     "sources": list[Source],
# }
#
# Source = {
#     "filename":       str,
#     "page":           int | None,
#     "chunk_text":     str,
#     "reranker_score": float,
# }

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly \
based on the provided document context.

Rules:
- Answer only from the context chunks provided
- If the context does not contain enough information, say so clearly
- Be factual, concise and direct
- Do not hallucinate or add information not present in the context
- Cite which document your answer comes from when possible"""

ANSWER_PROMPT = """Context chunks from the documents:
{context}

Question: {question}

Answer based strictly on the context above:"""


def build_llm_client():
    """
    Initialise and return an AzureChatOpenAI client using credentials
    and corporate gateway headers from config.
    Called ONCE at startup, stored in app.state.llm_client.

    Returns:
        AzureChatOpenAI instance
    """
    headers = {
        "x-service-line":            settings.service_line,
        "x-brand":                   settings.brand,
        "x-project":                 settings.project,
        "Content-Type":              "application/json",
        "Cache-Control":             "no-cache",
        "api-version":               settings.header_api_version,
        "Ocp-Apim-Subscription-Key": settings.api_key,
    }

    llm = AzureChatOpenAI(
        model=settings.model_name,
        api_version=settings.api_version,
        azure_endpoint=settings.end_point,
        api_key=settings.api_key,
        deployment_name=settings.deployment_id,
        default_headers=headers,
        temperature=0.1,       # low temperature — factual answers not creative
        max_tokens=1024,
    )
    return llm


def generate_answer(
    query: str,
    ranked_chunks: list[dict],
    llm_client,
) -> dict:
    """
    Build the prompt from ranked chunks, call Azure OpenAI, return response.

    Args:
        query:         rewritten query string
        ranked_chunks: list[RankedChunk] from reranker.py
        llm_client:    AzureChatOpenAI instance

    Returns:
        GeneratedResponse dict with "answer" and "sources"
    """
    context  = _build_context_string(ranked_chunks)
    prompt   = ANSWER_PROMPT.format(context=context, question=query)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response = llm_client.invoke(messages)

    return {
        "answer":  response.content.strip(),
        "sources": _build_sources(ranked_chunks),
    }


def _build_context_string(ranked_chunks: list[dict]) -> str:
    """
    Format ranked chunks into a numbered context string for the prompt.

    Example output:
        [1] From paper.pdf (page 2):
        Neural networks are composed of layers...

        [2] From report.docx (page None):
        The results show a 10% improvement...

    Args:
        ranked_chunks: list[RankedChunk]

    Returns:
        formatted context string
    """
    parts = []
    for i, chunk in enumerate(ranked_chunks, start=1):
        page_info = f"page {chunk['page']}" if chunk["page"] else "no page"
        parts.append(
            f"[{i}] From {chunk['filename']} ({page_info}):\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def _build_sources(ranked_chunks: list[dict]) -> list[dict]:
    """
    Convert ranked chunks into Source dicts for the response payload.

    Args:
        ranked_chunks: list[RankedChunk]

    Returns:
        list[Source]
    """
    return [
        {
            "filename":       chunk["filename"],
            "page":           chunk["page"],
            "chunk_text":     chunk["text"],
            "reranker_score": chunk["reranker_score"],
        }
        for chunk in ranked_chunks
    ]