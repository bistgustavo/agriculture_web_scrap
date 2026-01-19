# app/rag/embedding.py
from sentence_transformers import SentenceTransformer
from app.config import settings
import numpy as np

MODEL = SentenceTransformer(settings.EMBEDDING_MODEL)

def embed_texts(texts: list[str]) -> list[np.ndarray]:
    return MODEL.encode(texts, show_progress_bar=False, convert_to_numpy=True)

def embed_query(query: str) -> np.ndarray:
    return MODEL.encode([query], show_progress_bar=False, convert_to_numpy=True)[0]
