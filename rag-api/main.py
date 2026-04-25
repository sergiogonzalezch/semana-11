import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
from config import get_settings
from routers import health, agent

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

app = FastAPI(
    title="Café Aurora Agent API",
    description="Agente inteligente con RAG + Calculadora + Pedidos",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(agent.router)