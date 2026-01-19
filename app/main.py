# app/main.py
from fastapi import FastAPI
from app.api.chat import router as chat_router

app = FastAPI(title="Kheti WebSearch RAG")

app.include_router(chat_router, prefix="/api")
