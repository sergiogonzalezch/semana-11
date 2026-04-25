# evaluation/runner.py
# Orquesta la evaluación completa: agente + métricas custom + RAGAS.
# Es el "cerebro" del framework — usado por __main__.py y por los tests.
import json
import time
from collections import defaultdict
from typing import List

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from dependencies import get_agent_service
from evaluation.dataset import GoldenDataset, GoldenCase
from evaluation.metrics.custom import check_tool_used, check_keywords
from evaluation.metrics.ragas_runner import extract_rag_contexts, run_ragas


console = Console()


def _is_rag_case(case: GoldenCase) -> bool:
    """¿Este caso involucra search_documents? Solo estos van a RAGAS."""
    if case.expected_tool == "search_documents":
        return True
    if case.expected_tools and "search_documents" in case.expected_tools:
        return True
    return False


def run_evaluation(dataset_path: str) -> dict:
    """Ejecuta la evaluación completa.

    Flujo:
    1. Carga golden dataset (Pydantic valida)
    2. Corre el agente sobre cada caso (con progress bar)
    3. Calcula métricas custom (tool_accuracy, keyword_accuracy)
    4. Separa casos RAG → llama a RAGAS
    5. Devuelve todo consolidado

    Returns:
        dict con:
        - custom_metrics (tool_accuracy, keyword_accuracy, avg_iterations, avg_elapsed)
        - ragas_metrics (faithfulness, answer_relevancy, context_precision, context_recall)
        - results_by_case (detalle de cada caso — para failure_analysis)
        - failures_by_category
    """
    dataset = GoldenDataset.load(dataset_path)
    agent = get_agent_service()  # Patrón FastAPI — config centralizada

    console.rule(f"[bold green]Evaluación sobre {len(dataset.cases)} casos[/bold green]")

    # ─── Paso 1: Ejecutar agente sobre cada caso ───

    results_by_case = []
    tool_hits = 0
    keyword_hits = 0
    total_iterations = 0
    total_elapsed = 0
    failures_by_category = defaultdict(int)
    cases_by_category = defaultdict(int)

    rag_results = []  # Acumulador para RAGAS (solo casos RAG)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Ejecutando agente...", total=len(dataset.cases))

        for case in dataset.cases:
            cases_by_category[case.category] += 1

            start = time.time()
            response = agent.run(case.query)
            elapsed = time.time() - start

            tools_used = [s["tool"] for s in response["steps"]]
            tool_ok = check_tool_used(case, tools_used)
            keyword_ok = check_keywords(response["answer"], case.expected_answer_keywords)

            tool_hits += int(tool_ok)
            keyword_hits += int(keyword_ok)
            total_iterations += response["iterations"]
            total_elapsed += elapsed

            if not (tool_ok and keyword_ok):
                failures_by_category[case.category] += 1

            case_result = {
                "id": case.id,
                "category": case.category,
                "query": case.query,
                "answer": response["answer"],
                "ground_truth": case.ground_truth,
                "tools_used": tools_used,
                "steps": response["steps"],
                "expected_tool": case.expected_tool,
                "expected_tools": case.expected_tools,
                "tool_ok": tool_ok,
                "keyword_ok": keyword_ok,
                "iterations": response["iterations"],
                "elapsed_seconds": round(elapsed, 2),
            }
            results_by_case.append(case_result)

            # Acumular solo si es RAG para enviar a RAGAS
            if _is_rag_case(case):
                contexts = extract_rag_contexts(response["steps"])
                if contexts:  # Solo si realmente recuperó contexto
                    rag_results.append({
                        "query": case.query,
                        "answer": response["answer"],
                        "contexts": contexts,
                        "ground_truth": case.ground_truth,
                    })

            # Progress feedback
            status = "✓" if (tool_ok and keyword_ok) else "✗"
            progress.advance(task)
            console.print(
                f"  [{case.category:11}] {status} {case.id}: {case.query[:55]}",
                style="green" if status == "✓" else "red"
            )

    n = len(dataset.cases)
    custom_metrics = {
        "tool_accuracy": tool_hits / n,
        "keyword_accuracy": keyword_hits / n,
        "avg_iterations": total_iterations / n,
        "avg_elapsed_seconds": total_elapsed / n,
        "failures_by_category": dict(failures_by_category),
        "cases_by_category": dict(cases_by_category),
        "total_cases": n,
    }

    # ─── Paso 2: RAGAS sobre casos RAG ───

    ragas_metrics = run_ragas(rag_results)

    return {
        "custom_metrics": custom_metrics,
        "ragas_metrics": ragas_metrics,
        "results": results_by_case,
    }


def save_results(results: dict, path: str):
    """Guarda resultados en JSON (incluye todos los detalles para análisis posterior)."""
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    console.print(f"[green]✅ Resultados guardados en {path}[/green]")


def print_summary(results: dict):
    """Imprime tabla resumen con rich."""
    from rich.table import Table

    custom = results["custom_metrics"]
    ragas = results["ragas_metrics"]

    # Tabla métricas custom
    table = Table(title="Métricas Custom (agent-specific)", show_header=True)
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="bold")
    table.add_row("Tool Selection Accuracy", f"{custom['tool_accuracy']:.0%}")
    table.add_row("Keyword Accuracy", f"{custom['keyword_accuracy']:.0%}")
    table.add_row("Avg Iteraciones por query", f"{custom['avg_iterations']:.1f}")
    table.add_row("Avg Tiempo por query", f"{custom['avg_elapsed_seconds']:.2f}s")
    table.add_row("Total casos", str(custom["total_cases"]))
    console.print(table)

    # Tabla RAGAS
    if ragas.get("faithfulness") is not None:
        from evaluation.config import RAGAS_THRESHOLDS
        ragas_table = Table(title="Métricas RAGAS (industrial, solo casos RAG)", show_header=True)
        ragas_table.add_column("Métrica", style="cyan")
        ragas_table.add_column("Valor", style="bold")
        ragas_table.add_column("Threshold industrial", style="dim")
        for metric, value in ragas.items():
            threshold = RAGAS_THRESHOLDS.get(metric, 0)
            if value is None:
                ragas_table.add_row(metric, "[yellow]N/A[/yellow]", f">= {threshold}")
                continue
            status = "✓" if value >= threshold else "✗"
            style = "green" if value >= threshold else "red"
            ragas_table.add_row(
                metric,
                f"[{style}]{value:.3f} {status}[/{style}]",
                f">= {threshold}",
            )
        console.print(ragas_table)

    # Failures por categoría
    fail_table = Table(title="Failures por categoría (tool_accuracy + keyword_accuracy)")
    fail_table.add_column("Categoría", style="cyan")
    fail_table.add_column("Failures", style="bold")
    fail_table.add_column("Total", style="dim")
    for cat, total in custom["cases_by_category"].items():
        fails = custom["failures_by_category"].get(cat, 0)
        style = "red" if fails > 0 else "green"
        fail_table.add_row(cat, f"[{style}]{fails}[/{style}]", str(total))
    console.print(fail_table)