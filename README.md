# Finance RAG — Infosys Quarterly Results

A Retrieval-Augmented Generation assistant over Infosys's quarterly results press releases. Upload the PDFs, ask a question in plain English, and get an answer grounded in the documents with the source file and page shown.

## Company and source documents

**Company:** Infosys Limited (NSE, BSE, NYSE: INFY)

PDFs used (all "IFRS – INR Press Release", sourced from [infosys.com/investors/reports-filings/quarterly-results](https://www.infosys.com/investors/reports-filings/quarterly-results.html)):

| File | Period | Announced |
|---|---|---|
| `data/infosys_q2_fy25-26_oct2025.pdf` | Q2 FY25-26 (Jul–Sep 2025) | 16 Oct 2025 |
| `data/infosys_q3_fy25-26_jan2026.pdf` | Q3 FY25-26 (Oct–Dec 2025) | 14 Jan 2026 |
| `data/infosys_q4_fy25-26_apr2026.pdf` | Q4 FY25-26 (Jan–Mar 2026, full year) | 23 Apr 2026 |
| `data/infosys_q1_fy26-27_jul2026.pdf` | Q1 FY26-27 (Apr–Jun 2026, latest) | 23 Jul 2026 |

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your OpenAI API key
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux
# then edit .env and paste your key

# 4. Index the provided PDFs (one-off; also doable from the Streamlit UI)
python ingest.py

# 5. Run the app
streamlit run app.py
```

Optional FastAPI backend:

```bash
uvicorn api.main:app --reload
# docs at http://localhost:8000/docs
```

## Chunking

Chunk size **1100 characters**, overlap **150 characters**, recursive character splitting (paragraph → sentence → word boundaries, implemented in `ingest.py:chunk_text`).

**Why:** Infosys press releases mix narrative commentary with dense financial tables. A size near the top of the 800–1200 range keeps most single tables and multi-sentence points intact in one chunk, and the 150-character overlap keeps a sentence that straddles a boundary from losing its lead-in for either chunk.

## Architecture

- `ingest.py` — loads PDF pages (`pypdf`), chunks text, embeds with `text-embedding-3-small`, stores in a persistent ChromaDB collection (`chroma_db/`).
- `rag.py` — embeds the question, retrieves top-k chunks, sends them plus the question to `gpt-4o` (temperature 0.1) with a system prompt that enforces answering only from context.
- `app.py` — Streamlit UI: upload, index, ask, view answer + sources.
- `api/main.py` — optional FastAPI backend (`/ingest`, `/ask`, `/stats`) wrapping the same `ingest.py` / `rag.py` logic.

## Test questions and answers

*(Run the app with your own `OPENAI_API_KEY` and fill in the actual answers below before submitting — these are the exact questions to ask.)*

1. What was total revenue in the most recent quarter you loaded (Q1 FY26-27)?
   - **Answer:**
2. Compare net profit across all four quarters loaded. Which was highest?
   - **Answer:**
3. How did revenue in Q1 FY26-27 compare with Q1 FY25-26 (same quarter, previous year)?
   - **Answer:**
4. What did management say about the demand outlook or business environment?
   - **Answer:**
5. Which business segment or geography grew fastest, and by how much?
   - **Answer:**
6. What was the operating margin in each quarter, and is the trend rising or falling?
   - **Answer:**
7. Was any dividend declared? State the amount per share and the record date.
   - **Answer:**
8. What risks, headwinds, or challenges are mentioned in the documents?
   - **Answer:**
9. Give me a three-line summary of the latest quarter for a client email.
   - **Answer:**
10. **Trap question:** What is the CEO's personal shareholding in 2015?
    - **Answer:**

## Screenshots

*(Add screenshots of: the indexing confirmation, a successfully answered question with sources, and the trap question refusal.)*

## What didn't work well

*(Fill in honestly after testing — e.g. any question where retrieval pulled the wrong chunk, or a table that got mangled during PDF extraction.)*

## Demo video

*(Link to the 3-minute demo video here.)*
