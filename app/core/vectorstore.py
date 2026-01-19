# app/core/vectorstore.py
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance, SearchRequest
from app.config import settings
import numpy as np

# Connect to Qdrant
client = QdrantClient(
    url=settings.QDRANT_ENDPOINT,
    api_key=settings.QDRANT_API_KEY
)

# Ensure collection exists
try:
    collections = [c.name for c in client.get_collections().collections]
    if settings.QDRANT_COLLECTION not in collections:
        print(f"[Qdrant] Collection '{settings.QDRANT_COLLECTION}' not found. Creating...")
        client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        )
        print(f"[Qdrant] Collection '{settings.QDRANT_COLLECTION}' created successfully.")
    else:
        print(f"[Qdrant] Collection '{settings.QDRANT_COLLECTION}' exists.")
except Exception as e:
    print(f"[Qdrant] Error: {e}")


def store_documents(vectors: list[np.ndarray], docs: list[dict]):
    """Store embeddings + metadata into Qdrant."""
    points = []
    for i, v in enumerate(vectors):
        points.append(PointStruct(
            id=i,
            vector=v.tolist(),
            payload=docs[i]
        ))

    client.upsert(
        collection_name=settings.QDRANT_COLLECTION,
        points=points
    )
    print(f"[Qdrant] Stored {len(points)} documents.")


def search_vectors(query_vector: np.ndarray, top_k: int = None):
    """
    Search vectors in Qdrant - compatible with multiple API versions
    """
    top_k = top_k or settings.MAX_HITS
    
    # Try multiple methods to ensure compatibility
    try:
        # Method 1: Try query_points (newer API >= 1.7.0)
        search_result = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector.tolist(),
            limit=top_k,
            with_payload=True
        )
        
        hits = []
        for point in search_result.points:
            hits.append({
                "doc": point.payload,
                "score": point.score
            })
        return hits
        
    except AttributeError:
        pass
    
    try:
        # Method 2: Try search (older API)
        search_result = client.search(
            collection_name=settings.QDRANT_COLLECTION,
            query_vector=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )
        
        hits = []
        for point in search_result:
            hits.append({
                "doc": point.payload,
                "score": point.score
            })
        return hits
        
    except AttributeError:
        pass
    
    try:
        # Method 3: Try search_batch (alternative API)
        search_result = client.search_batch(
            collection_name=settings.QDRANT_COLLECTION,
            requests=[
                SearchRequest(
                    vector=query_vector.tolist(),
                    limit=top_k,
                    with_payload=True
                )
            ]
        )
        
        hits = []
        for point in search_result[0]:
            hits.append({
                "doc": point.payload,
                "score": point.score
            })
        return hits
        
    except Exception as e:
        print(f"[Qdrant] All search methods failed. Error: {e}")
        print(f"[Qdrant] Available methods: {[m for m in dir(client) if not m.startswith('_')]}")
        raise Exception(f"Unable to search in Qdrant. Please check your qdrant-client version. Error: {e}")