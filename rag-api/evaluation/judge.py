# evaluation/judge.py
# LLM-as-a-Judge con LangChain: evalúa dimensiones custom (correctness, tool_chaining, clarity).
# Complementa RAGAS — RAGAS evalúa RAG, este evalúa dimensiones específicas del agente.
import json

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from tenacity import retry, stop_after_attempt, wait_exponential

from config import get_settings


console = Console()


class JudgeScore(BaseModel):
    """Schema del output del judge — Pydantic valida automáticamente."""
    correctness: int = Field(
        ge=1, le=5,
        description="Precisión factual (especialmente números): 1=incorrecto, 5=perfecto"
    )
    tool_chaining: int = Field(
        ge=1, le=5,
        description="Encadenamiento correcto de tools en multi-tool. Usa 5 si es single-tool correcta."
    )
    clarity: int = Field(
        ge=1, le=5,
        description="Claridad y tono amigable de la respuesta"
    )
    reasoning: str = Field(description="Justificación breve en 1 oración")


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Eres un evaluador experto de asistentes AI de restaurantes. "
        "Evalúa respuestas en 3 dimensiones con score 1-5. "
        "Sé estricto — solo 5 si la respuesta es verdaderamente perfecta."
    )),
    ("human", (
        "PREGUNTA DEL USUARIO:\n{question}\n\n"
        "TOOLS USADAS POR EL AGENTE:\n{tools_used}\n\n"
        "CONTEXTO QUE VIO EL AGENTE:\n{context}\n\n"
        "RESPUESTA CORRECTA (ground truth):\n{ground_truth}\n\n"
        "RESPUESTA DEL AGENTE:\n{answer}\n\n"
        "Evalúa:\n"
        "- correctness: ¿los hechos (especialmente números) coinciden con ground_truth?\n"
        "  5=perfectos, 3=mayoría correctos, 1=números inventados\n"
        "- tool_chaining: ¿usó las tools correctas en el orden correcto?\n"
        "  5=perfecto (o single-tool correcta), 3=usó tools pero faltó alguna, 1=tools incorrectas\n"
        "- clarity: ¿respuesta clara y amigable?\n"
        "  5=muy clara, 3=aceptable, 1=confusa"
    ))
])


def build_judge_chain():
    """Chain LCEL del judge: prompt → ChatOpenAI con structured output."""
    settings = get_settings()

    llm = ChatOpenAI(
        model=settings.model_name,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    # with_structured_output: el LLM devuelve directamente JudgeScore, no un string
    structured_llm = llm.with_structured_output(JudgeScore)

    return JUDGE_PROMPT | structured_llm


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=4, max=20))
def _judge_single_case(chain, case_result: dict) -> JudgeScore:
    """Evalúa un caso con retry exponential."""
    tools_used = ", ".join(case_result["tools_used"]) or "(ninguna)"

    # Contexto: concatenar resultados completos de las tools (no previews)
    context = "\n---\n".join([
        f"Tool {s['tool']} → {s.get('result', s.get('result_preview', ''))}"
        for s in case_result.get("steps", [])
    ])[:2000]  # Truncar a 2000 chars para no exceder context window

    return chain.invoke({
        "question": case_result["query"],
        "tools_used": tools_used,
        "context": context or "(sin contexto — el agente no usó tools)",
        "ground_truth": case_result.get("ground_truth", "(sin ground_truth)"),
        "answer": case_result["answer"],
    })


def judge_from_results(baseline_path: str, output_path: str):
    """Aplica el judge a los resultados de una ejecución.

    Lee reports/baseline.json → genera reports/baseline_judge.json.
    """
    with open(baseline_path) as f:
        baseline = json.load(f)

    chain = build_judge_chain()
    scored = []

    console.rule(f"[bold cyan]LLM Judge sobre {len(baseline['results'])} casos[/bold cyan]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Judging...", total=len(baseline["results"]))

        for case in baseline["results"]:
            score = _judge_single_case(chain, case)

            scored.append({
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "correctness": score.correctness,
                "tool_chaining": score.tool_chaining,
                "clarity": score.clarity,
                "reasoning": score.reasoning,
            })

            progress.advance(task)
            console.print(
                f"  [{case['category']:11}] C:{score.correctness} Ch:{score.tool_chaining} "
                f"Cl:{score.clarity} — {case['query'][:55]}"
            )

    n = len(scored)
    aggregated = {
        "avg_correctness": sum(c["correctness"] for c in scored) / n,
        "avg_tool_chaining": sum(c["tool_chaining"] for c in scored) / n,
        "avg_clarity": sum(c["clarity"] for c in scored) / n,
        "total": n,
    }

    output = {"aggregated": aggregated, "scored_cases": scored}

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Print tabla resumen
    from rich.table import Table
    table = Table(title="LLM Judge Results (dimensiones custom)")
    table.add_column("Dimensión", style="cyan")
    table.add_column("Avg Score", style="bold")
    table.add_row("Correctness", f"{aggregated['avg_correctness']:.2f}/5")
    table.add_row("Tool Chaining", f"{aggregated['avg_tool_chaining']:.2f}/5")
    table.add_row("Clarity", f"{aggregated['avg_clarity']:.2f}/5")
    console.print(table)

    console.print(f"[green]✅ Judge scores guardados en {output_path}[/green]")