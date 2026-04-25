from functools import lru_cache
from config import get_settings
from services.agent_service import AgentService


@lru_cache()
def get_agent_service() -> AgentService:
    settings = get_settings()
    return AgentService(api_key=settings.openai_api_key, model=settings.model_name)