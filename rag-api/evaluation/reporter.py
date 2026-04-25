# evaluation/reporter.py
# Compara dos reports (baseline vs improved) y genera reporte markdown.
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table


console = Console()


def _delta(before: float, after: float, higher_is_better: bool = True) -> str:
    diff = after - before
    if abs(diff) < 0.001:
        return "="
    arrow = "↑" if diff > 0 else "↓"
    good = (diff > 0) == higher_is_better
    style = "green" if good else "red"
    return f"[{style}]{arrow} {diff:+.3f}[/{style}]"


def compare_reports(baseline_path: str, improved_path: str):
    """Compara 2 reports y muestra tabla de diffs."""
    with open(baseline_path) as f:
        b = json.load(f)
    with open(improved_path) as f:
        i = json.load(f)

    bc, bm = b["custom_metrics"], b["ragas_metrics"]
    ic, im = i["custom_metrics"], i["ragas_metrics"]

    console.rule(f"[bold]Comparación: {Path(baseline_path).name} → {Path(improved_path).name}[/bold]")

    # Custom
    t1 = Table(title="Métricas Custom")
    t1.add_column("Métrica", style="cyan")
    t1.add_column("Baseline")
    t1.add_column("Improved")
    t1.add_column("Δ", style="bold")
    t1.add_row("Tool Accuracy", f"{bc['tool_accuracy']:.0%}", f"{ic['tool_accuracy']:.0%}",
               _delta(bc['tool_accuracy'], ic['tool_accuracy']))
    t1.add_row("Keyword Accuracy", f"{bc['keyword_accuracy']:.0%}", f"{ic['keyword_accuracy']:.0%}",
               _delta(bc['keyword_accuracy'], ic['keyword_accuracy']))
    t1.add_row("Avg Iterations", f"{bc['avg_iterations']:.1f}", f"{ic['avg_iterations']:.1f}",
               _delta(bc['avg_iterations'], ic['avg_iterations'], higher_is_better=False))
    console.print(t1)

    # RAGAS
    if bm.get("faithfulness") is not None and im.get("faithfulness") is not None:
        t2 = Table(title="Métricas RAGAS")
        t2.add_column("Métrica", style="cyan")
        t2.add_column("Baseline")
        t2.add_column("Improved")
        t2.add_column("Δ", style="bold")
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            t2.add_row(
                metric,
                f"{bm[metric]:.3f}",
                f"{im[metric]:.3f}",
                _delta(bm[metric], im[metric]),
            )
        console.print(t2)


def render_report(report_path: str, format: str = "markdown", output_path: str = None):
    """Genera reporte markdown desde un report JSON."""
    with open(report_path) as f:
        r = json.load(f)

    if format == "markdown":
        lines = [f"# Evaluation Report — {Path(report_path).name}\n"]
        lines.append("## Custom Metrics\n")
        c = r["custom_metrics"]
        lines.append(f"- Tool Accuracy: {c['tool_accuracy']:.0%}")
        lines.append(f"- Keyword Accuracy: {c['keyword_accuracy']:.0%}")
        lines.append(f"- Avg Iterations: {c['avg_iterations']:.1f}")
        lines.append(f"- Avg Elapsed: {c['avg_elapsed_seconds']:.2f}s\n")

        m = r["ragas_metrics"]
        if m.get("faithfulness") is not None:
            lines.append("## RAGAS Metrics\n")
            for metric, value in m.items():
                lines.append(f"- {metric}: {value:.3f}")

        output = "\n".join(lines)
        out = output_path or report_path.replace(".json", ".md")
        Path(out).write_text(output)
        console.print(f"[green]✅ Report markdown en {out}[/green]")
    else:
        raise NotImplementedError(f"Format '{format}' no soportado aún")