# evaluation/metrics/custom.py
# Métricas que RAGAS no cubre: tool_accuracy, keyword_accuracy.
# Estas son agent-specific y domain-specific.
from typing import List

from evaluation.dataset import GoldenCase


def check_tool_used(case: GoldenCase, tools_used: List[str]) -> bool:
    """Tool selection accuracy — 3 casos:

    1. Multi-tool (expected_tools): todas deben aparecer en tools_used
    2. No-tool (expected_tool=None, expected_tools=None): tools_used vacío
    3. Single-tool (expected_tool set): la primera tool usada debe coincidir
    """
    if case.expected_tools:
        return set(case.expected_tools).issubset(set(tools_used))

    if case.expected_tool is None:
        return len(tools_used) == 0

    return len(tools_used) > 0 and tools_used[0] == case.expected_tool


def check_keywords(answer: str, keywords: List[str]) -> bool:
    """Keyword accuracy — de Week 9, mantiene consistencia para comparar.

    Pasa si > mitad de keywords aparecen en la respuesta (case-insensitive).
    Si no hay keywords, pasa trivialmente.
    """
    if not keywords:
        return True
    lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits >= len(keywords) // 2 + 1