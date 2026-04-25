# evaluation/tracing.py
# LangSmith integration — traces de evaluation runs para observability en producción.
# Opcional — solo se activa si LANGCHAIN_API_KEY está en .env.
import os


def setup_langsmith_if_configured():
    """Activa LangSmith tracing si las env vars están configuradas.

    Variables esperadas en .env:
    - LANGCHAIN_TRACING_V2=true
    - LANGCHAIN_API_KEY=<tu key de https://smith.langchain.com/>
    - LANGCHAIN_PROJECT=cafe-aurora-evaluation
    """
    if os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ.setdefault("LANGCHAIN_PROJECT", "cafe-aurora-evaluation")
        print("✅ LangSmith tracing activado")
        return True
    return False