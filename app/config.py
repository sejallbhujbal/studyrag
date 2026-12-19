"""
config.py - every setting for StudyRAG lives here.

Why one file? Every other module imports from here, so if you want to change
the chunk size or the LLM model you change it in ONE place, not in five.
Secrets (the Groq API key) are NOT written here: they are read from the
.env file, which is git-ignored.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------- Paths ----------
# ROOT_DIR = the project folder (one level above app/)
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")  # loads GROQ_API_KEY etc. into os.environ

DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"            # put your PDFs here (one subfolder per subject)
INDEX_DIR = DATA_DIR / "index"         # FAISS index is saved here
MANIFEST_PATH = INDEX_DIR / "manifest.json"  # record of which files are indexed

# ---------- Models ----------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"                  # 384-dim, runs on CPU
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # used in Step 2
# Your Groq account has no Llama access, so we use gpt-oss-120b (run
# "python -m app.check_groq" to see which models your key can use).
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # used in Step 3

# ---------- Chunking ----------
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 100   # characters shared between neighbouring chunks

# ---------- Retrieval (used from Step 2) ----------
# "vector" | "hybrid" | "hybrid_rerank"
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid_rerank")
CANDIDATES_K = 20     # how many chunks each retriever fetches before fusion/rerank
FINAL_K = 5           # how many chunks go to the LLM
# In hybrid_rerank mode, if the best cross-encoder score is below this, the
# notes don't cover the question -> "Not found" without calling the LLM.
# (Your tests: real matches scored +4 to +11, unrelated chunks about -11.)
RERANK_MIN_SCORE = -3.0

# Subjects shown in the UI. Ingestion accepts any tag, these are just defaults.
SUBJECTS = ["ML", "CNS", "DBMS"]

# ---------- Web app limits (protect the free Groq quota / server memory) ----------
MAX_UPLOAD_MB = 20          # per PDF
MAX_UPLOADS_PER_SESSION = 10
DEFAULT_SUBJECT = "General"


def get_groq_api_key() -> str:
    """Return the Groq key or raise a clear error if it is missing."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your "
            "key from https://console.groq.com/keys"
        )
    return key
