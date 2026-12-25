import time, logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .rag import Assistant

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="FinBase Support Assistant")
bot = Assistant()
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

class Chat(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    history: list[str] = Field(default_factory=list, max_length=10)

@app.get("/")
def home(): return FileResponse(STATIC_DIR / "index.html")

@app.get("/health")
def health(): return {"chunks": len(bot.retriever.chunks), "llm": bool(bot.client), "vectors": bot.retriever.vectors is not None}

@app.post("/api/chat")
def chat(body: Chat):
    if not body.question.strip(): raise HTTPException(422, "Question is empty")
    start = time.time()
    result = bot.ask(body.question, body.history)
    logging.info("status=%s seconds=%.2f", result["status"], time.time() - start)
    return result
