# evaluation/metrics/ragas_runner.py
# Wrapper de RAGAS con filtrado de casos no-RAG, retry con tenacity, y progress bar.
import math
from typing import List

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential
from rich.console import Console

from config import get_settings


console = Console()


def extract_rag_contexts(steps: List[dict]) -> List[str]:
    """Extrae los chunks completos de search_documents.

    CRÍTICO: usa step['result'] (completo), NO step['result_preview'] (truncado).
    RAGAS evalúa faithfulness contra el contexto completo — darle chunks
    truncados produce scores no confiables.
    """
    contexts = []
    for step in steps:
        if step["tool"] == "search_documents":
            # El resultado del tool es un string con los chunks separados por ---
            full_text = step.get("result", step.get("result_preview", ""))
            contexts.append(full_text)

            chunks = [c.strip() for c in full_text.split("---") if c.strip()]
            contexts.extend(chunks)

    return contexts


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=4, max=30))
def _evaluate_with_retry(dataset, metrics, llm, embeddings):
    """RAGAS evaluation con retry exponential — resiliente a rate limits/flakiness.

    @retry: hasta 3 intentos
    wait_exponential: 4s, 8s, 16s entre reintentos
    """
    return evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )


def run_ragas(rag_case_results: List[dict]) -> dict:
    """Ejecuta RAGAS sobre casos RAG únicamente.

    Args:
        rag_case_results: lista de dicts con 'query', 'answer', 'contexts', 'ground_truth'

    Returns:
        dict con 4 métricas RAGAS: faithfulness, answer_relevancy, context_precision, context_recall
    """
    if not rag_case_results:
        console.print("[yellow]⚠️  No hay casos RAG — skipping RAGAS[/yellow]")
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }

    settings = get_settings()

    # RAGAS internamente usa LangChain — config desde BaseSettings (patrón FastAPI)
    llm = ChatOpenAI(
        model=settings.model_name,
        api_key=settings.openai_api_key,
        temperature=0,
    )
    embeddings = OpenAIEmbeddings(api_key=settings.openai_api_key)

    # Dataset en formato HuggingFace (requerido por RAGAS)
    ragas_ds = Dataset.from_dict({
        "question": [r["query"] for r in rag_case_results],
        "answer": [r["answer"] for r in rag_case_results],
        "contexts": [r["contexts"] for r in rag_case_results],
        "ground_truth": [r["ground_truth"] for r in rag_case_results],
    })

    console.print(
        f"[cyan]⚖️  RAGAS sobre {len(rag_case_results)} casos RAG "
        f"(~{len(rag_case_results) * 4} LLM calls, 1-2 min)...[/cyan]"
    )

    result = _evaluate_with_retry(
        dataset=ragas_ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    # RAGAS puede devolver nan si algún caso falla silenciosamente.
    # Convertimos nan → None para que el JSON sea serializable y el downstream code
    # pueda distinguir "no evaluable" de "score bajo".
    def _clean(v):
        if isinstance(v, list):
            v = sum(v) / len(v) if v else float("nan")
        f = float(v)
        return None if math.isnan(f) else f

    return {
        "faithfulness": _clean(result["faithfulness"]),
        "answer_relevancy": _clean(result["answer_relevancy"]),
        "context_precision": _clean(result["context_precision"]),
        "context_recall": _clean(result["context_recall"]),
    }