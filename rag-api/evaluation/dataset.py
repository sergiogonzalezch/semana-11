# evaluation/dataset.py
# Modelo Pydantic del golden dataset + loader.
# Validación al cargar — si el JSON está mal formado, falla rápido.
from pathlib import Path
from typing import List, Optional
import json

from pydantic import BaseModel, Field, field_validator


class GoldenCase(BaseModel):
    """Un test case del golden dataset.

    Campos:
    - query: pregunta del usuario
    - category: tipo (rag, calculator, order, list_orders, multi_tool, no_tool)
    - expected_tool: tool esperada (single-tool o None para no-tool)
    - expected_tools: tools esperadas (multi-tool)
    - expected_answer_keywords: keywords que debe contener la respuesta
    - ground_truth: respuesta correcta textual (requerida por RAGAS)
    """
    id: str
    category: str
    query: str = Field(..., min_length=3)
    expected_tool: Optional[str] = None
    expected_tools: Optional[List[str]] = None
    expected_answer_keywords: List[str] = Field(default_factory=list)
    ground_truth: str = Field(..., min_length=1)

    @field_validator("category")
    @classmethod
    def validate_category(cls, v):
        allowed = {"rag", "calculator", "order", "list_orders", "multi_tool", "no_tool"}
        if v not in allowed:
            raise ValueError(f"category debe ser uno de {allowed}, no '{v}'")
        return v


class GoldenDataset(BaseModel):
    cases: List[GoldenCase]

    @classmethod
    def load(cls, path: str) -> "GoldenDataset":
        """Carga el dataset desde JSON con validación Pydantic."""
        with open(path) as f:
            raw = json.load(f)
        return cls(cases=[GoldenCase(**item) for item in raw])

    def by_category(self) -> dict:
        """Agrupa casos por categoría — útil para reportes."""
        grouped = {}
        for case in self.cases:
            grouped.setdefault(case.category, []).append(case)
        return grouped

    def rag_cases(self) -> List[GoldenCase]:
        """Casos donde el agente debería usar search_documents.
        RAGAS solo aplica a estos — en casos no-RAG no hay contexto a evaluar.
        """
        return [
            c for c in self.cases
            if c.expected_tool == "search_documents"
            or (c.expected_tools and "search_documents" in c.expected_tools)
        ]