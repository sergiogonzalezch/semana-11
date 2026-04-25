# evaluation/__main__.py
# CLI entry point: python -m evaluation [run|judge|analyze|compare|report] ...
# Usa argparse con subcommands (patrón estándar de Python CLIs).
import argparse
import sys
from pathlib import Path

from rich.console import Console

from evaluation.config import DEFAULT_DATASET, REPORTS_DIR
from evaluation.tracing import setup_langsmith_if_configured


console = Console()
setup_langsmith_if_configured()

def cmd_run(args):
    """python -m evaluation run --output reports/baseline.json"""
    from evaluation.runner import run_evaluation, save_results, print_summary

    dataset_path = args.dataset or str(DEFAULT_DATASET)
    output_path = args.output

    results = run_evaluation(dataset_path)
    print_summary(results)
    save_results(results, output_path)


def cmd_judge(args):
    """python -m evaluation judge reports/baseline.json --output reports/judge.json"""
    from evaluation.judge import judge_from_results

    output_path = args.output or args.baseline.replace(".json", "_judge.json")
    judge_from_results(args.baseline, output_path)


def cmd_analyze(args):
    """python -m evaluation analyze reports/baseline.json --judge reports/judge.json"""
    from evaluation.failure_analysis import analyze_from_files

    analyze_from_files(args.baseline, args.judge, args.output)


def cmd_compare(args):
    """python -m evaluation compare reports/baseline.json reports/improved.json"""
    from evaluation.reporter import compare_reports

    compare_reports(args.baseline, args.improved)


def cmd_report(args):
    """python -m evaluation report reports/improved.json --format markdown"""
    from evaluation.reporter import render_report

    render_report(args.report, args.format, args.output)


def main():
    parser = argparse.ArgumentParser(
        prog="python -m evaluation",
        description="Framework de evaluación para agents AI — runs, analyze, compare",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = subparsers.add_parser("run", help="Ejecuta evaluación completa (agente + RAGAS + custom)")
    p_run.add_argument("--dataset", help="Path al golden dataset (default: datasets/agent_golden_dataset.json)")
    p_run.add_argument("--output", required=True, help="Path para guardar resultados JSON")
    p_run.set_defaults(func=cmd_run)

    # judge
    p_judge = subparsers.add_parser("judge", help="LLM-as-a-Judge con LangChain sobre resultados")
    p_judge.add_argument("baseline", help="Path al baseline JSON")
    p_judge.add_argument("--output", help="Output path (default: <baseline>_judge.json)")
    p_judge.set_defaults(func=cmd_judge)

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Clasifica failures por tipo")
    p_analyze.add_argument("baseline", help="Path al baseline JSON")
    p_analyze.add_argument("--judge", help="Path al judge JSON (opcional)")
    p_analyze.add_argument("--output", help="Output path para análisis")
    p_analyze.set_defaults(func=cmd_analyze)

    # compare
    p_compare = subparsers.add_parser("compare", help="Compara dos reports (baseline vs improved)")
    p_compare.add_argument("baseline", help="Report baseline (más viejo)")
    p_compare.add_argument("improved", help="Report improved (más nuevo)")
    p_compare.set_defaults(func=cmd_compare)

    # report
    p_report = subparsers.add_parser("report", help="Genera reporte en markdown")
    p_report.add_argument("report", help="Path al report JSON")
    p_report.add_argument("--format", choices=["markdown", "html"], default="markdown")
    p_report.add_argument("--output", help="Output path")
    p_report.set_defaults(func=cmd_report)

    args = parser.parse_args()

    # Asegurar que reports/ existe (se usa por todos los comandos)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        args.func(args)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()