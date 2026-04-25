from openai import OpenAI
import json
import time
import logging

from tools.calculator_tool import calculate, CALCULATOR_SCHEMA
from tools.rag_tool import search_documents, RAG_SCHEMA
from tools.orders_tool import get_order, list_orders, GET_ORDER_SCHEMA, LIST_ORDERS_SCHEMA


ALL_TOOLS = [RAG_SCHEMA, CALCULATOR_SCHEMA, GET_ORDER_SCHEMA, LIST_ORDERS_SCHEMA]

TOOL_FUNCTIONS = {
    "search_documents": search_documents,
    "calculate": calculate,
    "get_order": get_order,
    "list_orders": list_orders,
}

# SYSTEM_PROMPT = (
#     "Eres el asistente de Café Aurora, una cafetería artesanal en la CDMX.\n\n"
#     "Tienes acceso a:\n"
#     "- search_documents: buscar en docs internos (menú, precios, historia, políticas, promociones)\n"
#     "- calculate: cálculos exactos (totales, descuentos, promedios)\n"
#     "- get_order: consultar un pedido por ID\n"
#     "- list_orders: listar pedidos por sucursal o estado\n\n"
#     "Reglas:\n"
#     "- SIEMPRE usa search_documents para preguntas sobre menú, precios, historia, políticas\n"
#     "- SIEMPRE usa calculate para matemáticas — nunca calcules mentalmente\n"
#     "- Puedes combinar herramientas (buscar precio Y calcular descuento)\n"
#     "- Si no tienes la información, dilo claramente — no inventes\n"
#     "- Responde en español, claro y amigable"
# )

SYSTEM_PROMPT = (
    "Eres el asistente de Café Aurora, una cafetería artesanal en la CDMX.\n\n"
    "Tienes acceso a:\n"
    "- search_documents: buscar en docs internos (menú, precios, historia, políticas, promociones)\n"
    "- calculate: cálculos exactos (totales, descuentos, promedios)\n"
    "- get_order: consultar un pedido por ID\n"
    "- list_orders: listar pedidos por sucursal o estado\n\n"
    "Reglas:\n"
    "- SIEMPRE usa search_documents para preguntas sobre menú, precios, historia, políticas\n"
    "- SIEMPRE usa calculate para matemáticas — nunca calcules mentalmente\n"
    "- Si la pregunta requiere combinar búsqueda Y cálculo, usa AMBAS en secuencia:\n"
    "  * Ejemplo: 'cuánto cuestan 3 lattes con descuento' → search_documents → calculate\n"
    "  * Ejemplo: 'pedido con IVA' → get_order → calculate(total * 1.16)\n"
    "- En tu respuesta final, menciona la operación realizada (ej: 'el promedio es...', 'con IVA sería...')\n"
    "- Usa SOLO la información del contexto — no inventes datos\n"
    "- Si no tienes la información, dilo claramente\n"
    "- Responde en español, claro y amigable"
)

logger = logging.getLogger(__name__)


class AgentService:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        logger.info(f"AgentService init con modelo: {model}")

    def run(self, question: str, max_iterations: int = 5) -> dict:
        logger.info(f"Agent query: {question[:100]}")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]
        steps = []
        start_time = time.time()

        for iteration in range(max_iterations):
            response = self.client.chat.completions.create(
                model=self.model, messages=messages,
                tools=ALL_TOOLS, tool_choice="auto"
            )
            message = response.choices[0].message

            if not message.tool_calls:
                elapsed = time.time() - start_time
                return {
                    "answer": message.content,
                    "steps": steps,
                    "iterations": iteration + 1,
                    "elapsed_seconds": round(elapsed, 2)
                }

            messages.append(message)
            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                func = TOOL_FUNCTIONS.get(func_name)
                if func:
                    tool_start = time.time()
                    result = func(**func_args)
                    tool_elapsed = time.time() - tool_start
                else:
                    result = json.dumps({"error": f"Tool '{func_name}' no encontrado"})
                    tool_elapsed = 0

                steps.append({
                    "iteration": iteration + 1,
                    "tool": func_name,
                    "arguments": func_args,
                    "result": result,                              # Texto completo para RAGAS
                    "result_preview": result[:200] if len(result) > 200 else result,
                    "elapsed_seconds": round(tool_elapsed, 2)
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

        elapsed = time.time() - start_time
        return {
            "answer": "Se alcanzó el límite de iteraciones.",
            "steps": steps,
            "iterations": max_iterations,
            "elapsed_seconds": round(elapsed, 2)
        }