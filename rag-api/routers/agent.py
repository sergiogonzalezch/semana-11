from fastapi import APIRouter, Depends, HTTPException
import logging

from models.agent import AgentRequest, AgentResponse
from services.agent_service import AgentService
from dependencies import get_agent_service

router = APIRouter(prefix="/agent", tags=["Agent"])
logger = logging.getLogger(__name__)


@router.post("", response_model=AgentResponse)
def ask_agent(
    request: AgentRequest,
    agent: AgentService = Depends(get_agent_service)
):
    try:
        logger.info(f"Request: {request.question[:100]}")
        return agent.run(question=request.question, max_iterations=request.max_iterations)
    except ValueError as e:
        logger.error(f"Bad request: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(status_code=500, detail="Error procesando la pregunta.")