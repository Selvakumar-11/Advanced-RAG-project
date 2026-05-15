# app/core/evaluator.py
# Responsibility: Score the generated answer using RAGAs metrics.
# Runs after generation, before caching.
# Returns scores + a pass/warn/fail gate decision.

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from datasets import Dataset
from app.core.config import settings


# EvaluationResult = {
#     "confidence_score":  float,   # from reranker scores
#     "faithfulness":      float,   # RAGAs: is answer grounded in chunks?
#     "answer_relevance":  float,   # RAGAs: does answer address the query?
#     "context_precision": float,   # RAGAs: were retrieved chunks useful?
#     "overall_score":     float,   # mean of all four scores
#     "gate":              str,     # "pass" | "warn" | "fail"
#     "gate_reason":       str,
# }


def evaluate_response(
    query: str,
    answer: str,
    ranked_chunks: list[dict],
    confidence_score: float,
    llm_client,
) -> dict:
    """
    Run RAGAs evaluation metrics + confidence score.
    Returns EvaluationResult dict.

    Args:
        query:            rewritten query string
        answer:           generated answer text
        ranked_chunks:    list[RankedChunk] used as context
        confidence_score: float from reranker.compute_confidence_score()
        llm_client:       AzureChatOpenAI client (RAGAs uses it as judge LLM)

    Returns:
        EvaluationResult dict
    """
    try:
        ragas_scores = _run_ragas_metrics(query, answer, ranked_chunks, llm_client)
    except Exception as e:
        print(f"[evaluator] WARNING — RAGAs evaluation failed: {e}")
        # If RAGAs fails, fall back to confidence score only
        ragas_scores = {
            "faithfulness":      confidence_score,
            "answer_relevance":  confidence_score,
            "context_precision": confidence_score,
        }

    overall_score = round(
        (
            confidence_score
            + ragas_scores["faithfulness"]
            + ragas_scores["answer_relevance"]
            + ragas_scores["context_precision"]
        ) / 4,
        4,
    )

    gate, gate_reason = _apply_threshold_gate({
        "confidence_score":  confidence_score,
        "faithfulness":      ragas_scores["faithfulness"],
        "overall_score":     overall_score,
    })

    return {
        "confidence_score":  confidence_score,
        "faithfulness":      ragas_scores["faithfulness"],
        "answer_relevance":  ragas_scores["answer_relevance"],
        "context_precision": ragas_scores["context_precision"],
        "overall_score":     overall_score,
        "gate":              gate,
        "gate_reason":       gate_reason,
    }


def _run_ragas_metrics(
    query: str,
    answer: str,
    ranked_chunks: list[dict],
    llm_client,
) -> dict:
    """
    Run faithfulness, answer_relevancy, context_precision via RAGAs.

    RAGAs expects a HuggingFace Dataset with columns:
        question, answer, contexts, ground_truth (optional)

    Args:
        query, answer, ranked_chunks, llm_client

    Returns:
        dict with keys: faithfulness, answer_relevance, context_precision
    """
    # RAGAs needs contexts as a list of strings per question
    contexts = [chunk["text"] for chunk in ranked_chunks]

    dataset = Dataset.from_dict({
        "question":    [query],
        "answer":      [answer],
        "contexts":    [contexts],
        "ground_truth": [""],      # not used for our metrics but required by RAGAs
    })

    # Wrap AzureChatOpenAI in RAGAs LLM wrapper
    ragas_llm = LangchainLLMWrapper(llm_client)

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=ragas_llm,
    )

    scores = result.to_pandas().iloc[0]

    return {
        "faithfulness":      round(float(scores.get("faithfulness",      0.0)), 4),
        "answer_relevance":  round(float(scores.get("answer_relevancy",  0.0)), 4),
        "context_precision": round(float(scores.get("context_precision", 0.0)), 4),
    }


def _apply_threshold_gate(eval_scores: dict) -> tuple[str, str]:
    """
    Decide pass / warn / fail based on thresholds from config.

    Gate logic:
        pass — confidence AND faithfulness both above threshold
        warn — one of them below threshold
        fail — overall_score below 0.4 OR both below threshold

    Args:
        eval_scores: dict with confidence_score, faithfulness, overall_score

    Returns:
        tuple (gate: str, gate_reason: str)
    """
    confidence  = eval_scores["confidence_score"]
    faithfulness_score = eval_scores["faithfulness"]
    overall     = eval_scores["overall_score"]

    conf_ok  = confidence        >= settings.confidence_threshold
    faith_ok = faithfulness_score >= settings.faithfulness_threshold

    if overall < 0.4:
        return "fail", (
            f"Overall score {overall} is below minimum threshold 0.4. "
            f"The documents may not contain relevant information."
        )

    if not conf_ok and not faith_ok:
        return "fail", (
            f"Both confidence ({confidence}) and faithfulness ({faithfulness_score}) "
            f"are below threshold ({settings.confidence_threshold}). "
            f"Answer may be unreliable."
        )

    if not conf_ok:
        return "warn", (
            f"Confidence score ({confidence}) below threshold "
            f"({settings.confidence_threshold}). Retrieved chunks may be weakly relevant."
        )

    if not faith_ok:
        return "warn", (
            f"Faithfulness score ({faithfulness_score}) below threshold "
            f"({settings.faithfulness_threshold}). Answer may contain information "
            f"not found in the documents."
        )

    return "pass", "All evaluation scores are above threshold."