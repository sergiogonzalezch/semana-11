from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    openai_api_key: str
    model_name: str = "gpt-4o-mini"
    chroma_path: str = "./chroma_db_advanced"
    collection_name: str = "cafe_aurora_v2"
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()