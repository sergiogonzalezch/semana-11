# evaluation/config.py
# Thresholds del framework de evaluación.
# Single source of truth — usado por runner, failure_analysis, y tests.
from pathlib import Path


# ─── Paths ───

PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DATASET = DATASETS_DIR / "agent_golden_dataset.json"


# ─── Thresholds RAGAS (umbrales industriales) ───
# Basados en papers de la industria: Faithfulness > 0.85 es "producción".
# Fuente: https://docs.ragas.io/en/latest/concepts/metrics/

RAGAS_THRESHOLDS = {
    "faithfulness": 0.85,       # Detección de alucinaciones
    "answer_relevancy": 0.80,   # Respuesta responde la pregunta
    "context_precision": 0.70,  # Chunks recuperados son relevantes
    "context_recall": 0.70,     # Chunks cubren la info de ground_truth
}


# ─── Thresholds custom (agent-specific) ───

CUSTOM_THRESHOLDS = {
    "tool_accuracy": 0.85,
    "max_avg_iterations": 3.5,
    "max_avg_elapsed": 8.0,
    "max_failures_per_category": {
        "rag": 1,
        "calculator": 0,
        "order": 0,
        "list_orders": 0,
        "multi_tool": 2,
        "no_tool": 0,
    },
}


# ─── Thresholds LLM judge (dimensiones custom) ───

JUDGE_THRESHOLDS = {
    "min_correctness": 4.0,
    "min_tool_chaining": 4.0,
    "min_clarity": 3.5,
}


# ─── Cost tracking (para awareness) ───

# gpt-4o-mini pricing al 2026-03 (verifica en https://openai.com/pricing)
PRICE_PER_1M_INPUT_TOKENS_USD = 0.15
PRICE_PER_1M_OUTPUT_TOKENS_USD = 0.60