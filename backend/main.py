from __future__ import annotations

import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.rag_pipeline import UPLOAD_DIR, answer_query, index_pdf, setup_langsmith_tracing

load_dotenv()

app = FastAPI(title="PDF RAG with LangSmith", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/")
def root():
    return {
        "message": "PDF RAG backend is running.",
        "langsmith": setup_langsmith_tracing(),
    }


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = Path(file.filename).name
    pdf_path = UPLOAD_DIR / safe_name

    try:
        with pdf_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        result = index_pdf(pdf_path)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask")
def ask_question(request: QueryRequest):
    try:
        return answer_query(question=request.question, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/upload-and-ask")
async def upload_and_ask(
    file: UploadFile = File(...),
    question: str = Form(...),
    top_k: int = Form(4),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = Path(file.filename).name
    pdf_path = UPLOAD_DIR / safe_name

    try:
        with pdf_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        index_result = index_pdf(pdf_path)
        answer_result = answer_query(question=question, top_k=top_k)
        return {"indexing": index_result, "rag_answer": answer_result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
