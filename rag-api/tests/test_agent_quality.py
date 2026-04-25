# tests/test_agent_quality.py
# Regression tests (quality) + endpoint tests (FastAPI TestClient).
# pytest tests/ -v
import json
import pytest

from fastapi.testclient import TestClient

from main import app
from dependencies import get_agent_service
from evaluation.config import (
    RAGAS_THRESHOLDS,
    CUSTOM_THRESHOLDS,
    DEFAULT_DATASET,
)
from evaluation.runner import run_evaluation


# ==============================================================
# REGRESSION TESTS — lento (~4-5 min con RAGAS)
# ==============================================================

@pytest.fixture(scope="module")
def evaluation_results():
    """Ejecuta run_evaluation una sola vez para todos los regression tests."""
    return run_evaluation(str(DEFAULT_DATASET))


def test_tool_accuracy(evaluation_results):
    actual = evaluation_results["custom_metrics"]["tool_accuracy"]
    threshold = CUSTOM_THRESHOLDS["tool_accuracy"]
    assert actual >= threshold, f"Tool accuracy {actual:.2%} < {threshold:.2%}"


def test_avg_iterations(evaluation_results):
    actual = evaluation_results["custom_metrics"]["avg_iterations"]
    threshold = CUSTOM_THRESHOLDS["max_avg_iterations"]
    assert actual <= threshold, f"Avg iterations {actual:.2f} > {threshold}"


def test_avg_elapsed(evaluation_results):
    actual = evaluation_results["custom_metrics"]["avg_elapsed_seconds"]
    threshold = CUSTOM_THRESHOLDS["max_avg_elapsed"]
    assert actual <= threshold, f"Avg elapsed {actual:.2f}s > {threshold}s"


@pytest.mark.parametrize("category", list(CUSTOM_THRESHOLDS["max_failures_per_category"].keys()))
def test_category_failures(evaluation_results, category):
    failures = evaluation_results["custom_metrics"]["failures_by_category"].get(category, 0)
    limit = CUSTOM_THRESHOLDS["max_failures_per_category"][category]
    assert failures <= limit, f"Category '{category}': {failures} failures > {limit}"


def test_ragas_faithfulness(evaluation_results):
    """RAGAS faithfulness — detección de alucinaciones."""
    actual = evaluation_results["ragas_metrics"].get("faithfulness")
    if actual is None:
        pytest.skip("No hay casos RAG para evaluar con RAGAS")
    threshold = RAGAS_THRESHOLDS["faithfulness"]
    assert actual >= threshold, (
        f"Faithfulness {actual:.3f} < {threshold}. El agente está alucinando."
    )


def test_ragas_answer_relevancy(evaluation_results):
    actual = evaluation_results["ragas_metrics"].get("answer_relevancy")
    if actual is None:
        pytest.skip("No hay casos RAG")
    threshold = RAGAS_THRESHOLDS["answer_relevancy"]
    assert actual >= threshold, f"Answer relevancy {actual:.3f} < {threshold}"


def test_ragas_context_precision(evaluation_results):
    actual = evaluation_results["ragas_metrics"].get("context_precision")
    if actual is None:
        pytest.skip("No hay casos RAG")
    threshold = RAGAS_THRESHOLDS["context_precision"]
    assert actual >= threshold, (
        f"Context precision {actual:.3f} < {threshold}. El retriever trae chunks irrelevantes."
    )


# ==============================================================
# ENDPOINT TESTS — rápido (<1s, sin OpenAI)
# Patrón oficial FastAPI: TestClient + dependency_overrides
# ==============================================================

class FakeAgentService:
    """Servicio falso para endpoint tests — sin OpenAI, sin red."""

    def run(self, question: str, max_iterations: int = 5) -> dict:
        if question == "fail":
            raise ValueError("Simulated error")
        return {
            "answer": f"Respuesta fake para: {question}",
            "steps": [{
                "iteration": 1,
                "tool": "search_documents",
                "arguments": {"query": question},
                "result": "chunk completo aquí",
                "result_preview": "chunk truncado",
                "elapsed_seconds": 0.01,
            }],
            "iterations": 2,
            "elapsed_seconds": 0.02,
        }


@pytest.fixture
def client():
    """TestClient con AgentService mockeado via dependency_overrides.

    Patrón oficial FastAPI (https://fastapi.tiangolo.com/advanced/testing-dependencies/)
    """
    app.dependency_overrides[get_agent_service] = lambda: FakeAgentService()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "search_documents" in data["tools"]


def test_agent_endpoint_valid(client):
    response = client.post("/agent", json={"question": "¿precio del latte?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data["iterations"] >= 1


def test_agent_endpoint_rejects_short(client):
    """Pydantic rechaza questions < 3 chars → 422."""
    response = client.post("/agent", json={"question": "ab"})
    assert response.status_code == 422


def test_agent_endpoint_handles_value_error(client):
    """ValueError → HTTP 400 (como declara routers/agent.py)."""
    response = client.post("/agent", json={"question": "fail"})
    assert response.status_code == 400