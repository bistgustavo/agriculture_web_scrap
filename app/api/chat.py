# app/api/chat.py
from fastapi import APIRouter
from pydantic import BaseModel
from app.core.pipeline import run_web_rag

router = APIRouter()

class ChatRequest(BaseModel):
    query: str
    lang: str = "ne"  # default Nepali

@router.post("/chat")
async def chat(payload: ChatRequest):
    result = await run_web_rag(payload.query, payload.lang)
    return result
