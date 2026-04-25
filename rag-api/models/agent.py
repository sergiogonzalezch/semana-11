from pydantic import BaseModel, Field
from typing import List, Dict


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=3)
    max_iterations: int = Field(default=5, ge=1, le=10)


class ToolStep(BaseModel):
    iteration: int
    tool: str
    arguments: Dict
    result: str
    result_preview: str
    elapsed_seconds: float


class AgentResponse(BaseModel):
    answer: str
    steps: List[ToolStep]
    iterations: int
    elapsed_seconds: float