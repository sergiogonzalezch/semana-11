# evaluation/failure_analysis.py
# Clasifica casos fallidos por failure mode, combinando custom + RAGAS + judge.
import json
from collections import defaultdict

from rich.console import Console
from rich.table import Table

from evaluation.config import RAGAS_THRESHOLDS, JUDGE_THRESHOLDS


console = Console()


def classify_failure(case: dict, ragas: dict, judge_case: dict = None) -> list:
    """Clasifica failure modes de un caso combinando las 3 fuentes de métricas.

    Returns: lista de failure modes (un caso puede tener múltiples).
    """
    failures = []
    expected_tool = case.get("expected_tool")
    expected_tools = case.get("expected_tools")
    tools_used = case.get("tools_used", [])

    # 1. Tool selection failures (custom)
    if not case["tool_ok"]:
        if expected_tools:
            missing = set(expected_tools) - set(tools_used)
            if missing and tools_used:
                failures.append("missing_tool")
            elif not tools_used:
                failures.append("no_tool_when_needed")
            else:
                failures.append("wrong_tool")
        elif expected_tool is None and tools_used:
            failures.append("tool_when_not_needed")
        elif expected_tool is not None and not tools_used:
            failures.append("no_tool_when_needed")
        elif expected_tool and tools_used[0] != expected_tool:
            failures.append("wrong_tool")

    # 2. Keyword failure (custom)
    if not case["keyword_ok"]:
        failures.append("keyword_miss")

    # 3. RAGAS failures (solo aplica a casos con RAG)
    is_rag = "search_documents" in tools_used
    if is_rag and ragas:
        if ragas.get("faithfulness") and ragas["faithfulness"] < RAGAS_THRESHOLDS["faithfulness"]:
            failures.append("hallucination_risk")
        if ragas.get("answer_relevancy") and ragas["answer_relevancy"] < RAGAS_THRESHOLDS["answer_relevancy"]:
            failures.append("low_relevancy")
        if ragas.get("context_precision") and ragas["context_precision"] < RAGAS_THRESHOLDS["context_precision"]:
            failures.append("weak_retrieval")

    # 4. Judge failures (dimensiones custom)
    if judge_case:
        if judge_case.get("tool_chaining", 5) < JUDGE_THRESHOLDS["min_tool_chaining"]:
            failures.append("low_tool_chaining")
        if judge_case.get("clarity", 5) < JUDGE_THRESHOLDS["min_clarity"]:
            failures.append("low_clarity")

    return failures


# Sugerencias de fix por failure mode
FIX_SUGGESTIONS = {
    "wrong_tool": "Revisar `description` del tool schema — el LLM no distingue cuándo usarlo",
    "missing_tool": "Agregar ejemplos de encadenamiento al SYSTEM_PROMPT",
    "no_tool_when_needed": "SYSTEM_PROMPT debe ser más explícito: 'SIEMPRE usa X para Y'",
    "tool_when_not_needed": "Agregar caso a SYSTEM_PROMPT: 'para saludos, responde directo sin tools'",
    "keyword_miss": "SYSTEM_PROMPT: 'menciona la operación realizada en la respuesta final'",
    "hallucination_risk": "SYSTEM_PROMPT: 'Usa SOLO la información del contexto — no inventes'",
    "low_relevancy": "SYSTEM_PROMPT: 'responde directamente la pregunta, sin divagar'",
    "weak_retrieval": "Ajustar chunking, k del retriever, o agregar hybrid search (BM25)",
    "low_tool_chaining": "Agregar ejemplos de encadenamiento con pasos numerados al SYSTEM_PROMPT",
    "low_clarity": "SYSTEM_PROMPT: 'responde en español, tono amigable'",
}


def analyze_from_files(baseline_path: str, judge_path: str = None, output_path: str = None) -> dict:
    """Analiza failures y guarda resultado."""
    with open(baseline_path) as f:
        baseline = json.load(f)

    judge_by_id = {}
    if judge_path:
        with open(judge_path) as f:
            judge = json.load(f)
        judge_by_id = {c["id"]: c for c in judge["scored_cases"]}

    ragas = baseline.get("ragas_metrics", {})

    failure_counts = defaultdict(int)
    failure_examples = defaultdict(list)
    failed_cases = []

    for case in baseline["results"]:
        modes = classify_failure(case, ragas, judge_by_id.get(case["id"]))
        if modes:
            failed_cases.append({
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "failures": modes,
                "tools_used": case["tools_used"],
                "expected_tool": case.get("expected_tool"),
                "expected_tools": case.get("expected_tools"),
            })
            for m in modes:
                failure_counts[m] += 1
                if len(failure_examples[m]) < 3:
                    failure_examples[m].append({
                        "id": case["id"],
                        "query": case["query"][:80],
                    })

    analysis = {
        "total_cases": len(baseline["results"]),
        "failed_cases_count": len(failed_cases),
        "failure_counts": dict(failure_counts),
        "failure_examples": dict(failure_examples),
        "failed_cases": failed_cases,
    }

    # Print
    console.rule("[bold red]Failure Analysis[/bold red]")
    console.print(f"Total cases: {analysis['total_cases']}")
    console.print(f"Casos con failure: {analysis['failed_cases_count']}")

    if failure_counts:
        table = Table(title="Failures por tipo (con fix sugerido)")
        table.add_column("Failure Mode", style="red")
        table.add_column("Count", style="bold")
        table.add_column("Fix Sugerido", style="cyan")
        for mode, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
            table.add_row(mode, str(count), FIX_SUGGESTIONS.get(mode, "—"))
        console.print(table)

        for mode, examples in failure_examples.items():
            console.print(f"\n[yellow]Ejemplos de {mode}:[/yellow]")
            for ex in examples:
                console.print(f"  [{ex['id']}] {ex['query']}")
    else:
        console.print("[green]✅ ¡No hay failures![/green]")

    if output_path:
        with open(output_path, "w") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        console.print(f"[green]✅ Análisis guardado en {output_path}[/green]")

    return analysis