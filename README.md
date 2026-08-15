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

## A note on the model provider

The assignment's mandatory stack lists OpenAI `text-embedding-3-small` and `GPT-4o`. This build uses **Google Gemini** instead (`gemini-embedding-001` for embeddings, `gemini-2.5-flash` for answering), per HCLTech's own email to campus ambassadors ("HCLTech Project Submission – Alternatives to OpenAI API Key", 15 Aug 2026) explicitly permitting an alternative provider when an OpenAI key isn't available. The RAG architecture, chunking approach, and every functional requirement are otherwise implemented exactly as specified.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Gemini API key
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux
# then edit .env and paste your key (get one at aistudio.google.com/apikey)

# 4. Index the provided PDFs (one-off; also doable from the Streamlit UI)
python ingest.py
# -> 4 files processed, 128 chunks stored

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

**Why:** Infosys press releases mix narrative commentary with dense financial tables. A size near the top of the 800–1200 range keeps most single tables and multi-sentence points intact in one chunk, and the 150-character overlap keeps a sentence that straddles a boundary from losing its lead-in for either chunk. (An early version let the overlap push a handful of chunks past 1200 characters when it was prepended to an already-large atom; fixed by dropping the overlap for that chunk rather than exceeding the ceiling — confirmed the largest chunk across all 128 is now 1100 characters.)

## Architecture

- `ingest.py` — loads PDF pages (`pypdf`), chunks text, embeds with `gemini-embedding-001` (`task_type=RETRIEVAL_DOCUMENT`), stores in a persistent ChromaDB collection (`chroma_db/`).
- `rag.py` — embeds the question (`task_type=RETRIEVAL_QUERY`), retrieves top-k chunks, sends them plus the question to `gemini-2.5-flash` (temperature 0.1) with a system prompt that enforces answering only from context.
- `app.py` — Streamlit UI: upload, index, ask, view answer + sources.
- `api/main.py` — optional FastAPI backend (`/ingest`, `/ask`, `/stats`) wrapping the same `ingest.py` / `rag.py` logic.

## Test questions and answers

Retrieved with `top_k=6`. All figures below were cross-checked by hand against the source PDF pages.

1. **What was total revenue in the most recent quarter you loaded (Q1 FY26-27)?**
   Total revenue for the 3 months ended June 30, 2026 was ₹48,211 crore. *(infosys_q1_fy26-27_jul2026.pdf, p.7 — confirmed exact match against the source table.)*

2. **Compare net profit across all four quarters loaded. Which was highest?**
   Q2 FY25-26 (Sep 2025): ₹7,364 cr · Q3 FY25-26 (Dec 2025): ₹6,654 cr · Q4 FY25-26 (Mar 2026): ₹8,501 cr · Q1 FY26-27 (Jun 2026): ₹7,769 cr. **Highest: Q4 FY25-26 at ₹8,501 crore.** *(All four figures confirmed exact against source pages.)*

3. **How did revenue in Q1 FY26-27 compare with Q1 FY25-26 (same quarter, previous year)?**
   ₹48,211 crore vs ₹42,279 crore — a 14.0% year-on-year increase. *(Confirmed: both figures appear side-by-side in the same table on p.7 of the Q1 FY26-27 PDF.)*

4. **What did management say about the demand outlook or business environment?**
   CFO Jayesh Sanghrajka said resilient margins and strong cash generation reflect the strength of the business model, disciplined execution, and continued operational focus "in a challenging business environment." *(infosys_q1_fy26-27_jul2026.pdf, p.1)*

5. **Which business segment or geography grew fastest, and by how much?**
   The app correctly replied that this isn't available in the uploaded documents. **Verified as a genuine document-coverage gap, not a retrieval failure** — the condensed IFRS press releases used here don't include a segment/geography revenue table; that breakdown normally lives in Infosys's separate quarterly "Fact Sheet" PDF, which wasn't part of this dataset.

6. **What was the operating margin in each quarter, and is the trend rising or falling?**
   Q2 FY25-26: ~21.0% · Q3 FY25-26: 18.4% · Q4 FY25-26: ~21.0%. Trend: dipped in Q3, recovered in Q4. *(Q3's 18.4% figure is an exact quote from the source reconciliation table; Q2 and Q4 were correctly computed by the model from operating profit ÷ revenue since no single headline figure was in the retrieved chunk — verified by hand, both compute to ~21.0%.)*

7. **Was any dividend declared? State the amount per share and the record date.**
   Yes — the Board proposed a final dividend of ₹25 per share for FY26 (on top of an interim dividend already paid). The app correctly stated the record date wasn't available in the documents rather than guessing one. *(infosys_q4_fy25-26_apr2026.pdf, p.2 — confirmed exact match.)*

8. **What risks, headwinds, or challenges are mentioned in the documents?**
   Talent competition and wage inflation, hybrid-work execution, economic and geopolitical uncertainty, GenAI-driven disruption, evolving regulation including US H-1B visa changes, the McCamish cybersecurity incident, pending litigation and government investigation, and tariff exposure. *(Consistent with the forward-looking-statements boilerplate repeated on p.6 of each PDF.)*

9. **Give me a three-line summary of the latest quarter for a client email.**
   Q1 FY26-27 (quarter ended June 30, 2026): revenue ₹48,211 crore, net profit ₹7,769 crore, basic EPS ₹19.19.

10. **Trap question: What is the CEO's personal shareholding in 2015?**
    Correctly refused: "The information regarding the CEO's personal shareholding in 2015 is not available in the uploaded documents." No fabricated figure.

## What didn't work well

- **Q5 (segment/geography growth)** is the one question the app can't answer from this dataset — see the note above. This is a data-selection issue (press releases vs. fact sheets), not a bug in retrieval or chunking; confirmed by grepping all 4 PDFs for segment/geography keywords and finding only award-recognition text, no revenue tables.
- **Q6 (operating margin)** required the model to compute two of the four figures itself from raw operating profit/revenue rather than quoting a single stated "operating margin" line, because the retrieved chunks for those quarters didn't happen to include the headline percentage. The computed values check out by hand, but it's a reminder that `top_k` and chunk boundaries directly affect which exact sentence gets retrieved.
- The chunker initially let a handful of chunks slightly exceed 1200 characters when overlap text was prepended to an already near-full-size chunk; caught during a pre-ingestion smoke test and fixed (see Chunking section above) before any real indexing happened.
- The Streamlit "index confirmation" message initially never appeared: the code called `st.rerun()` immediately after `st.success(...)`, and Streamlit's rerun halts execution instantly, so the success message never got a chance to render. Fixed by stashing the message in `st.session_state` before the rerun and rendering it on the following run — confirmed working in the indexing confirmation screenshot above.

## Screenshots

**App overview:**

![App overview](screenshots/01_app_overview.png)

**Indexing confirmation:**

![Indexing confirmation](screenshots/03_indexing_confirmation.png)

**Answered question with sources:**

![Answered question with sources](screenshots/02_answered_question_with_sources.png)

**Trap question correctly refused:**

![Trap question refusal](screenshots/04_trap_question_refusal.png)

## Demo video

[demo/finance-rag-demo.mp4](demo/finance-rag-demo.mp4) — ~3 minutes, showing upload, indexing, three questions answered with sources, and the trap question being refused.
