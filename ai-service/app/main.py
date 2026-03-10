from fastapi import UploadFile, File
import os
import shutil
from fastapi import FastAPI, Query
from pydantic import BaseModel
from app.rag.vector_store import load_index
from app.rag.embedder import get_embeddings
from app.rag.vector_store import search
from app.rag.generator import generate_answer
from app.ingestion.index_builder import build_index_from_pdf
from fastapi.middleware.cors import CORSMiddleware

chat_memory = {}

app = FastAPI()
@app.on_event("startup")
def startup_event():
    load_index()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health_check():
    return {"status": "NyayaAI backend running"}


@app.get("/test-embedding")
def test_embedding():
    text = ["Hello this is a legal document."]
    vector = get_embeddings(text)
    return {
        "vector_length": len(vector[0]),
        "sample_value": float(vector[0][0])
    }


@app.get("/test-pdf")
def test_pdf():
    build_index_from_pdf("sample.pdf")
    return {"message": "PDF indexed successfully"}


@app.get("/search")
def search_docs(q: str = Query(...)):
    results = search(q, k=2)
    return {"query": q, "results": results}


class QueryRequest(BaseModel):
    question: str
    chat_id: str


# @app.post("/ask")
# def ask_question(request: QueryRequest):
#     try:
#         retrieved_items = search(request.question, k=3)

#         retrieved_chunks = [item["content"] for item in retrieved_items]

#         answer = generate_answer(request.question, retrieved_chunks)

#         return {
#             "status": "success",
#             "question": request.question,
#             "answer": answer.strip(),
#             "sources": [
#                 {
#                     "file": item["source"],
#                     "snippet": item["content"][:300]
#                 }
#                 for item in retrieved_items
#             ]
#         }

#     except Exception as e:
#         return {
#             "status": "error",
#             "message": str(e)
#         }

##################
@app.post("/ask")
def ask_question(request: QueryRequest):
    try:
        if request.chat_id not in chat_memory:
            chat_memory[request.chat_id] = []

        # Retrieve documents
        retrieved_items = search(request.question, k=3)
        retrieved_chunks = [item["content"] for item in retrieved_items]

        # Get chat history
        history = chat_memory[request.chat_id]

        # Generate answer
        result = generate_answer(
            request.question,
            retrieved_chunks,
            history
        )

        answer_text = result["text"]
        confidence = result["confidence"]

        # Save conversation
        chat_memory[request.chat_id].append({
            "role": "user",
            "content": request.question
        })

        chat_memory[request.chat_id].append({
            "role": "assistant",
            "content": answer_text
        })

        return {
            "status": "success",
            "chat_id": request.chat_id,
            "answer": answer_text.strip(),
            "confidence_score": confidence,
            "citations": [
                {
                    "id": i + 1,
                    "file": item["source"]
                }
                for i, item in enumerate(retrieved_items)
            ]
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

from fastapi import UploadFile, File
import shutil
import os

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    os.makedirs("uploaded_docs", exist_ok=True)

    file_path = f"uploaded_docs/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    build_index_from_pdf(file_path)

    return {"message": "PDF indexed successfully"}    

@app.get("/metrics")
def get_metrics():
    return {
        "model": "Fine-tuned FLAN-T5-small",
        "retriever": "FAISS IndexFlatL2",
        "embedding_model": "sentence-transformers",
        "features": [
            "Multi-document RAG",
            "Persistent Vector Store",
            "Fine-tuned Response Formatting",
            "Confidence Scoring",
            "Chat Memory"
        ]
    }