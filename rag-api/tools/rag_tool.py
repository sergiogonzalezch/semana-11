import chromadb
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import get_settings


def _build_vectorstore():
    settings = get_settings()
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
    return Chroma(
        client=chroma_client,
        collection_name=settings.collection_name,
        embedding_function=embeddings
    )


_vectorstore = None


def _get_vs():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = _build_vectorstore()
    return _vectorstore


def search_documents(query: str, k: int = 3) -> str:
    try:
        docs = _get_vs().similarity_search(query, k=k)
        if not docs:
            return "No se encontraron documentos relevantes."
        return "\n\n---\n\n".join(
            f"[{doc.metadata.get('source', '?').split('/')[-1]}]\n{doc.page_content}"
            for doc in docs
        )
    except Exception as e:
        return f"Error buscando: {str(e)}"


RAG_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": (
            "Busca en documentos internos de Café Aurora (menú, precios, historia, "
            "políticas, promociones). NO sirve para cálculos ni datos en tiempo real."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Pregunta o tema a buscar"},
                "k": {"type": "integer", "description": "Número de docs (default: 3)", "default": 3}
            },
            "required": ["query"]
        }
    }
}