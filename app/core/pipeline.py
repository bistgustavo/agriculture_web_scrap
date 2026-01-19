# app/core/pipeline.py
from app.core.web_search import get_web_documents
from app.core.embedding import embed_texts, embed_query
from app.core.vectorstore import store_documents, search_vectors
from app.config import settings

async def run_web_rag(query: str, lang: str = "ne"):
    # Fetch documents from web
    docs = await get_web_documents(query, lang, max_results=settings.MAX_WEB_RESULTS)
    if not docs:
        return {"answer": "No reliable agricultural information found.", "confidence": 0}

    # Generate embeddings and store
    vectors = embed_texts([d["text"] for d in docs])
    store_documents(vectors, docs)

    # Query the vector store
    query_vector = embed_query(query)
    hits = search_vectors(query_vector, top_k=settings.MAX_HITS)

    if not hits:
        return {"answer": "No reliable agricultural information found.", "confidence": 0}

    # Build answer from top hits
    context_chunks = []
    similarities = []
    
    for hit in hits:
        doc = hit.get("doc", {})
        score = hit.get("score", 0.0)
        
        # Extract text from document
        if doc and "text" in doc:
            context_chunks.append(doc["text"])
            similarities.append(score)  # vector similarity score

    # Combine all context
    answer = "\n\n".join(context_chunks)
    avg_confidence = sum(similarities) / len(similarities) if similarities else 0

    return {
        "answer": answer,
        "confidence": round(avg_confidence, 2)
    }