# 📚 StudyRAG

**A study assistant that answers questions only from your own semester notes, and cites the file and page for every claim.**

Upload your lecture PDFs (ML, CNS, DBMS...), ask a question, and StudyRAG finds the right slides with **hybrid search + reranking**, then writes an answer with citations like `[Unit_VI_RL.pdf, p.56]`. If the topic isn't in your notes, it says **"Not found in your notes."** instead of making something up. It also writes **exam-style answers (2 / 5 / 10 marks)** and **MCQ quizzes** from your notes.

> 🔗 **Live demo:** _coming soon_ · Built with Python, LangChain, FAISS, sentence-transformers, Groq and Streamlit

---

## ✨ Features

| Feature | What it does |
|---|---|
| 📄 **PDF ingestion** | Reads PDFs page by page (PyMuPDF), tags each chunk with file, page and subject, and skips files that are already indexed (content hash). Handles empty, scanned, corrupt and password-protected PDFs. |
| 🔎 **Hybrid retrieval** | BM25 keyword search + FAISS vector search, merged with **Reciprocal Rank Fusion**, then a **cross-encoder reranks** the top 20 and keeps the best 5. Optional subject filter. |
| 💬 **Cited answers** | The LLM answers only from the retrieved passages and cites every claim as `[filename, p.X]`. Citations are checked against the pages actually retrieved. |
| 🚫 **"Not found" guard** | If the reranker's best score is too low, the app replies "Not found in your notes." **without calling the LLM**. |
| 📝 **Exam mode** | 2 marks: short definition · 5 marks: key points + example · 10 marks: intro, detailed points, diagram description, conclusion. |
| ❓ **Quiz generator** | MCQs (4 options, answer, explanation, source page) generated as JSON from random parts of your notes, with scoring in the UI. |
| 🔒 **Private uploads** | Everyone starts with the sample notes; a visitor's own uploads are kept only in their browser session's memory and are never saved or shown to others. |
| 📊 **Evaluation** | Hit@5 and MRR for all three retrieval modes on a hand-labelled question set. |

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (ingest/ingest.py)"]
        A[PDFs] --> B[PyMuPDF<br/>text per page]
        B --> C[RecursiveCharacterTextSplitter<br/>800 chars, 100 overlap]
        C --> D[bge-small-en-v1.5<br/>embeddings]
        D --> E[(FAISS index<br/>+ manifest)]
    end

    subgraph Retrieval["Retrieval (app/retriever.py)"]
        Q[Question] --> V[FAISS top 20]
        Q --> K[BM25 top 20]
        V --> F[Reciprocal Rank Fusion]
        K --> F
        F --> R[Cross-encoder rerank<br/>ms-marco-MiniLM-L-6-v2]
        R --> T[Top 5 chunks]
    end

    subgraph Answering["Answering (app/rag.py, app/quiz.py)"]
        T --> G{Best score<br/>above threshold?}
        G -- no --> N["Not found in your notes."]
        G -- yes --> P[Strict prompt<br/>+ exam format]
        P --> L[Groq LLM]
        L --> O[Answer with<br/>file, page citations]
    end

    E --> V
    E --> K
    O --> UI[Streamlit UI<br/>Ask + Quiz tabs]
    N --> UI
```

## 📁 Project structure

```
studyrag/
├── app/
│   ├── config.py        # all settings in one place (paths, models, chunk size, k)
│   ├── retriever.py     # vector / hybrid / hybrid_rerank search
│   ├── rag.py           # prompt, Groq call, citations, exam mode
│   ├── quiz.py          # MCQ generation (JSON) and scoring
│   ├── main.py          # Streamlit app
│   └── check_groq.py    # lists the Groq models your API key can use
├── ingest/
│   └── ingest.py        # PDF -> chunks -> embeddings -> FAISS
├── eval/
│   ├── evaluate.py      # Hit@5 and MRR for each retrieval mode
│   └── questions.csv    # question, expected_file, expected_page
├── data/
│   ├── pdfs/            # your PDFs, one folder per subject (git-ignored)
│   └── index/           # FAISS index (git-ignored, built locally)
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Setup

**You need:** Python 3.11+ and a free Groq API key from [console.groq.com/keys](https://console.groq.com/keys).

### macOS / Linux
```bash
git clone https://github.com/<your-username>/studyrag.git
cd studyrag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then open .env and paste your GROQ_API_KEY
```

### Windows (PowerShell)
```powershell
git clone https://github.com/<your-username>/studyrag.git
cd studyrag
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # then open .env and paste your GROQ_API_KEY
```

The embedding model (~130 MB) and reranker (~90 MB) download automatically on the first run.

> **Tip:** if you use Anaconda, start tools with `python -m ...` (for example `python -m streamlit`) so they run from the project's `.venv`.

## ▶️ How to run

**1. Index your notes**, putting PDFs in `data/pdfs/<SUBJECT>/`, or passing a path:
```bash
python -m ingest.ingest                                  # everything in data/pdfs/
python -m ingest.ingest notes.pdf --subject ML           # one file
python -m ingest.ingest path/to/folder --subject DBMS    # a whole folder
```

**2. Start the app:**
```bash
python -m streamlit run app/main.py
```
Open http://localhost:8501, ask a question in the **Ask** tab, or generate a test in the **Quiz** tab.

**Command-line tools** (handy for testing):
```bash
python -m app.retriever "what is q learning" --compare           # compare the 3 search modes
python -m app.rag "explain q learning" --subject ML --marks 10   # exam-style answer
python -m app.quiz --subject ML -n 3                             # quiz as JSON
python -m app.check_groq                                         # which Groq models work
```

**Settings:** change chunk size, top-k, the "not found" threshold and more in `app/config.py`. `GROQ_MODEL` and `RETRIEVAL_MODE` can also be set in `.env`.

## 📊 Evaluation

`eval/questions.csv` lists questions whose answer is on a known page. `eval/evaluate.py` checks where that page ranks in the top 5 for each retrieval mode:

- **Hit@5**: share of questions where the correct page is in the top 5 ("did we find it?")
- **MRR** (Mean Reciprocal Rank): average of 1/rank ("how high did we rank it?")

```bash
python -m eval.evaluate --details
```

| Mode | Hit@5 | MRR |
|---|---|---|
| vector | _TBD_ | _TBD_ |
| hybrid (BM25 + FAISS, RRF) | _TBD_ | _TBD_ |
| hybrid + rerank | _TBD_ | _TBD_ |

_Test set: N questions over M PDFs (ML, DBMS). Results are saved to `eval/results.csv`; paste them here._

## 🧩 Design decisions

- **Why hybrid search?** Vector search understands meaning ("how does an agent learn from rewards?") but blurs exact terms and acronyms like *SARSA*, *3NF* or *RSA*. BM25 matches exact keywords. Study notes are full of both, so each covers the other's blind spot.
- **Why Reciprocal Rank Fusion?** BM25 scores (0 to ∞) and cosine similarities (−1 to 1) can't be added directly. RRF uses only ranks: `score = Σ 1 / (60 + rank)`.
- **Why a cross-encoder reranker?** It reads the question and chunk *together*, which is more accurate than comparing two separate vectors. It's too slow to run over every chunk, so it only reranks the fused top 20.
- **Why 800-character chunks with 100 overlap?** Big enough to hold a definition with its explanation, small enough that the top 5 stay focused. Chunks never cross a page, so every chunk has exactly one page number to cite.
- **How hallucination is reduced:** a reranker score gate before the LLM, a strict prompt with an exact fallback sentence, low temperature, and a check that every citation matches a retrieved page.
- **Quiz sources are added in code**, from the passage each question was generated from, so page references are always correct.
- **Privacy:** visitors' uploads live only in that browser session's memory (`st.session_state`) and are never written to disk.
- **LLM:** Groq's `openai/gpt-oss-120b` by default (set `GROQ_MODEL` to change it; `python -m app.check_groq` lists what your key can use).

## 🔮 Future improvements
- OCR for scanned PDFs (Tesseract / `ocrmypdf`)
- Captions for diagrams in slides using a vision model, so diagrams become searchable
- Query rewriting for short follow-up questions
- Streaming answers token by token
- Answer-quality evaluation (faithfulness, relevancy) in addition to retrieval metrics

## 🛠️ Tech stack
Python · LangChain · FAISS · PyMuPDF · sentence-transformers (bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2) · rank-bm25 · Groq · Streamlit · pandas
