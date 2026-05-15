# app/core/rewriter.py
# Responsibility: Rewrite the raw user query into a cleaner,
# retrieval-friendly version before hybrid search.
# If rewriting fails for any reason, falls back to the original query.

from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import settings


SYSTEM_PROMPT = """You are a search query optimiser for a document retrieval system.

Given a user question, rewrite it into a clear, keyword-rich query that will 
retrieve the most relevant document chunks.

Rules:
- Keep it concise (one sentence max)
- Expand abbreviations (e.g. "ML" -> "machine learning")
- Add relevant synonyms if helpful
- Do NOT answer the question, only rewrite the query
- If the query is already clear, return it as-is
- Return ONLY the rewritten query, no explanation"""


def rewrite_query(raw_query: str, llm_client) -> str:
    """
    Rewrite the raw user query using Azure OpenAI.
    Falls back to raw_query if the LLM call fails.

    Args:
        raw_query:  original query string from the user
        llm_client: AzureChatOpenAI instance from generator.py

    Returns:
        rewritten query string
    """
    try:
        prompt   = _build_rewrite_prompt(raw_query)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
        response = llm_client.invoke(messages)
        rewritten = response.content.strip()

        # Safety check — if LLM returns empty or very long response, use original
        if not rewritten or len(rewritten) > 500:
            return raw_query

        print(f"[rewriter] '{raw_query}' -> '{rewritten}'")
        return rewritten

    except Exception as e:
        # Never break the pipeline because of query rewriting
        print(f"[rewriter] WARNING — rewrite failed, using original query: {e}")
        return raw_query


def _build_rewrite_prompt(raw_query: str) -> str:
    """
    Fill the rewrite prompt template with the user query.

    Args:
        raw_query: original query string

    Returns:
        formatted prompt string
    """
    return f"Original query: {raw_query}\nRewritten query:"