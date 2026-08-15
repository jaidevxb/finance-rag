"""Retrieve the most relevant chunks for a question and ask GPT-4o to answer from them."""

from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest import EMBEDDING_MODEL, get_collection

load_dotenv()

LLM_MODEL = "gemini-2.5-flash"
LLM_TEMPERATURE = 0.1
DEFAULT_TOP_K = 5

SYSTEM_PROMPT = (
    "You are a financial research assistant. Answer only from the context provided "
    "below, which is drawn from the company's quarterly results PDFs. If the context "
    "does not contain the answer, say the information is not available in the uploaded "
    "documents. Do not use outside knowledge and do not guess. Cite figures exactly as "
    "they appear in the context."
)

_client = genai.Client()


def retrieve(question: str, top_k: int = DEFAULT_TOP_K):
    collection = get_collection()
    q_embedding = _client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[question],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    ).embeddings[0].values
    results = collection.query(query_embeddings=[q_embedding], n_results=top_k)

    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    return list(zip(documents, metadatas))


def answer_question(question: str, top_k: int = DEFAULT_TOP_K) -> dict:
    retrieved = retrieve(question, top_k=top_k)

    if not retrieved:
        return {
            "answer": "The information is not available in the uploaded documents (no documents have been indexed yet).",
            "sources": [],
        }

    context_blocks = [
        f"[Source: {meta['source']}, page {meta['page']}]\n{doc}" for doc, meta in retrieved
    ]
    context = "\n\n---\n\n".join(context_blocks)

    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = _client.models.generate_content(
        model=LLM_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=LLM_TEMPERATURE,
        ),
    )
    answer = response.text

    seen = set()
    sources = []
    for _, meta in retrieved:
        key = (meta["source"], meta["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"file": meta["source"], "page": meta["page"]})

    return {"answer": answer, "sources": sources}
