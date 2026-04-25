from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "Café Aurora Agent API",
        "version": "2.0.0",
        "tools": ["search_documents", "calculate", "get_order", "list_orders"]
    }