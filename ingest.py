"""Load PDFs, chunk their text, embed the chunks, and store them in ChromaDB."""

import os
import re

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "finance_rag"
EMBEDDING_MODEL = "gemini-embedding-001"

CHUNK_SIZE = 1100
CHUNK_OVERLAP = 150

_client = genai.Client()


def get_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"embedding_model": EMBEDDING_MODEL},
    )


def load_pdf_pages(path: str) -> list[tuple[int, str]]:
    """Returns a list of (page_number, page_text), 1-indexed pages."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            pages.append((i, text))
    return pages


def _split_into_atoms(text: str, chunk_size: int) -> list[str]:
    """Break text into pieces no larger than chunk_size, preferring paragraph
    then sentence then word boundaries so chunks don't get cut mid-thought."""
    atoms = []
    paragraphs = re.split(r"\n\s*\n", text)
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            atoms.append(para)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", para)
        buf = ""
        for sent in sentences:
            if len(sent) > chunk_size:
                words = sent.split(" ")
                wbuf = ""
                for w in words:
                    if len(wbuf) + len(w) + 1 > chunk_size:
                        if wbuf:
                            atoms.append(wbuf)
                        wbuf = w
                    else:
                        wbuf = (wbuf + " " + w).strip()
                if wbuf:
                    atoms.append(wbuf)
            elif len(buf) + len(sent) + 1 > chunk_size:
                if buf:
                    atoms.append(buf)
                buf = sent
            else:
                buf = (buf + " " + sent).strip()
        if buf:
            atoms.append(buf)
    return atoms


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Recursive-style character splitting: pack paragraph/sentence/word atoms
    into chunks up to chunk_size, carrying the tail of each chunk forward as
    overlap into the next so context isn't lost at chunk boundaries."""
    atoms = _split_into_atoms(text, chunk_size)
    chunks = []
    current = ""
    for atom in atoms:
        candidate = (current + " " + atom).strip() if current else atom
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                overlap_tail = current[-chunk_overlap:] if chunk_overlap else ""
                seeded = (overlap_tail + " " + atom).strip()
                # Drop the overlap if the atom alone is already near full size,
                # so a single chunk never exceeds chunk_size.
                current = seeded if len(seeded) <= chunk_size else atom
            else:
                current = atom
    if current:
        chunks.append(current)
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = _client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        embeddings.extend([e.values for e in resp.embeddings])
    return embeddings


def ingest_files(file_paths: list[str]) -> tuple[int, int]:
    """Loads, chunks, embeds, and stores the given PDFs. Returns (files_processed, chunks_stored)."""
    collection = get_collection()

    all_chunks, all_metadatas, all_ids = [], [], []

    for path in file_paths:
        filename = os.path.basename(path)
        pages = load_pdf_pages(path)
        for page_num, page_text in pages:
            for idx, chunk in enumerate(chunk_text(page_text)):
                all_chunks.append(chunk)
                all_metadatas.append({"source": filename, "page": page_num})
                all_ids.append(f"{filename}::p{page_num}::c{idx}")

    if not all_chunks:
        return len(file_paths), 0

    embeddings = embed_texts(all_chunks)
    collection.upsert(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=all_metadatas,
    )
    return len(file_paths), len(all_chunks)


if __name__ == "__main__":
    data_dir = "data"
    pdfs = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]
    n_files, n_chunks = ingest_files(pdfs)
    print(f"{n_files} files processed, {n_chunks} chunks stored")
