"""Optional FastAPI backend exposing /ingest, /ask, and /stats.

Run with: uvicorn api.main:app --reload
Docs at:  http://localhost:8000/docs
"""

import os
import sys
import tempfile

from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingest import COLLECTION_NAME, EMBEDDING_MODEL, get_collection, ingest_files
from rag import DEFAULT_TOP_K, LLM_MODEL, answer_question

app = FastAPI(title="Finance RAG API")


class AskRequest(BaseModel):
    question: str
    top_k: int = DEFAULT_TOP_K


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    with tempfile.TemporaryDirectory() as tmp_dir:
        paths = []
        for f in files:
            path = os.path.join(tmp_dir, f.filename)
            with open(path, "wb") as out:
                out.write(await f.read())
            paths.append(path)
        n_files, n_chunks = ingest_files(paths)
    return {"files": n_files, "chunks": n_chunks}


@app.post("/ask")
def ask(request: AskRequest):
    return answer_question(request.question, top_k=request.top_k)


@app.get("/stats")
def stats():
    collection = get_collection()
    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
    }
