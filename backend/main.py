import os
import shutil
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from backend.rag_pipeline import (
    extract_text_from_pdf,
    split_text_into_chunks,
    store_chunks,
    retrieve_chunks,
    generate_answer
)

app = FastAPI(
    title="Multi-Document RAG Backend",
    description="FastAPI backend for PDF-based RAG assistant",
    version="1.0.0"
)

UPLOAD_DIR = "data"
os.makedirs(UPLOAD_DIR, exist_ok=True)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Multi-Document RAG Backend is running"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pages_data = extract_text_from_pdf(file_path, file.filename)
    chunks = split_text_into_chunks(pages_data)
    stored_count = store_chunks(chunks)

    return {
        "message": "PDF uploaded and indexed successfully",
        "filename": file.filename,
        "pages_extracted": len(pages_data),
        "chunks_stored": stored_count
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        results = retrieve_chunks(request.question, n_results=2)

        if not results["documents"] or not results["documents"][0]:
            return {
                "question": request.question,
                "answer": "No documents found. Please upload and index a PDF first.",
                "sources": [],
                "retrieved_context": []
            }

        retrieved_chunks = results["documents"][0]
        metadatas = results["metadatas"][0]

        context = "\n\n".join(retrieved_chunks)
        answer = generate_answer(request.question, context)

        sources = [
            {
                "filename": meta.get("filename", "Unknown"),
                "page": meta.get("page", "Unknown")
            }
            for meta in metadatas
        ]

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources,
            "retrieved_context": retrieved_chunks
        }

    except Exception as e:
        return {
            "question": request.question,
            "answer": f"Backend error occurred: {str(e)}",
            "sources": [],
            "retrieved_context": []
        }

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources,
        "retrieved_context": retrieved_chunks
    }