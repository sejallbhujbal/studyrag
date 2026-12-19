"""
retriever.py - Step 2: find the best chunks for a question.

Three modes (set RETRIEVAL_MODE in config.py or .env):

  "vector"        FAISS only. Finds chunks with similar MEANING.
                  Good: "how does an agent learn from rewards?"
                  Weak: exact terms like "SARSA", "3NF", "RSA".

  "hybrid"        FAISS + BM25 (keyword search), merged with
                  Reciprocal Rank Fusion (RRF). BM25 catches exact terms,
                  FAISS catches meaning; together they cover each other.

  "hybrid_rerank" hybrid -> take top 20 -> a cross-encoder reads each
                  (question, chunk) pair together and scores it -> keep top 5.
                  Slowest but most accurate.

Why RRF?  BM25 scores go from 0 to infinity, cosine similarity from -1 to 1,
so you can't just add them. RRF ignores the scores and only uses the RANK:
        rrf_score(chunk) = sum over retrievers of 1 / (60 + rank)
A chunk ranked high by both retrievers wins.

Try it from the project root:
    python -m app.retriever "what is q learning" --subject ML
    python -m app.retriever "what is q learning" --compare
"""

import argparse
import re
import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*")

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app import config
from ingest.ingest import load_index, new_store

MODES = ("vector", "hybrid", "hybrid_rerank")
RRF_K = 60  # standard constant from the original RRF paper

# Very common words that carry no meaning for keyword search
_STOPWORDS = set(
    "a an the is are was were be been of to in on for and or with by as at from "
    "that this these those it its what which who how why when where do does did "
    "can could will would should explain define describe write short note".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, keep letters/digits, drop stopwords. 'Q-Learning' -> ['q', 'learning']"""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]


# The cross-encoder is big, so ONE copy is shared by every user of the app.
_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(config.RERANK_MODEL)
    return _reranker


class StudyRetriever:
    """Holds a FAISS store + a BM25 index over the same chunks, and answers
    retrieve(question) calls in any of the three modes.

    In the web app every visitor gets their OWN StudyRetriever: it starts as a
    copy of the shared sample notes (loaded from disk), and their uploads are
    added to that copy in memory only, so no one else ever sees them."""

    def __init__(self, load_shared: bool = True):
        self.store = load_index() if load_shared else None  # None = no notes yet
        self._rebuild()

    def _rebuild(self) -> None:
        """Refresh the chunk list and BM25 after the store changes."""
        self.docs: list[Document] = (
            list(self.store.docstore._dict.values()) if self.store else []
        )
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs]) if self.docs else None

    def add_documents(self, chunks: list[Document]) -> None:
        """Add new chunks (e.g. a visitor's upload). Memory only, not saved."""
        if not chunks:
            return
        if self.store is None:
            self.store = new_store(chunks)
        else:
            self.store.add_documents(chunks)
        self._rebuild()

    # ---------- helpers ----------
    @property
    def is_empty(self) -> bool:
        return not self.docs

    def subjects(self) -> list[str]:
        return sorted({d.metadata.get("subject", "") for d in self.docs})

    def summary(self) -> dict:
        """{(owner, subject): {"files": set, "chunks": n}} for the sidebar."""
        out = {}
        for d in self.docs:
            key = (d.metadata.get("owner", "sample"), d.metadata.get("subject", ""))
            e = out.setdefault(key, {"files": set(), "chunks": 0})
            e["files"].add(d.metadata["source"])
            e["chunks"] += 1
        return out

    @property
    def reranker(self):
        return get_reranker()

    # ---------- the three building blocks ----------
    def vector_search(self, query: str, k: int, subject: str | None) -> list[Document]:
        """Meaning-based search with FAISS."""
        flt = {"subject": subject} if subject else None
        # With a filter, FAISS first fetches fetch_k chunks and then drops the
        # wrong subject, so we fetch all of them (our index is small).
        return self.store.similarity_search(query, k=k, filter=flt, fetch_k=len(self.docs))

    def bm25_search(self, query: str, k: int, subject: str | None) -> list[Document]:
        """Keyword search with BM25. Chunks with score 0 share no words: skipped."""
        tokens = tokenize(query)
        if not tokens or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if subject and self.docs[i].metadata.get("subject") != subject:
                continue
            out.append(self.docs[i])
            if len(out) == k:
                break
        return out

    @staticmethod
    def rrf_merge(result_lists: list[list[Document]], k: int) -> list[tuple[Document, float]]:
        """Reciprocal Rank Fusion of several ranked lists."""
        scores, by_id = {}, {}
        for results in result_lists:
            for rank, doc in enumerate(results, start=1):
                cid = doc.metadata["chunk_id"]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
                by_id[cid] = doc
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(by_id[c], scores[c]) for c in best]

    def rerank(self, query: str, docs: list[Document], k: int) -> list[tuple[Document, float]]:
        """Cross-encoder reads question + chunk together -> relevance score."""
        if not docs:
            return []
        scores = self.reranker.predict([(query, d.page_content) for d in docs])
        pairs = sorted(zip(docs, scores), key=lambda p: p[1], reverse=True)[:k]
        return [(d, float(s)) for d, s in pairs]

    # ---------- main entry point ----------
    def retrieve(self, query: str, subject: str | None = None,
                 mode: str | None = None, k: int | None = None) -> list[Document]:
        """Return the top-k chunks for a question.
        Each returned Document is a copy with metadata['score'] and ['rank'] added."""
        mode = mode or config.RETRIEVAL_MODE
        k = k or config.FINAL_K
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Use one of {MODES}")
        query = query.strip()
        if not query or self.is_empty:
            return []

        n = config.CANDIDATES_K
        if mode == "vector":
            docs = self.vector_search(query, k, subject)
            scored = [(d, None) for d in docs]
        else:
            fused = self.rrf_merge(
                [self.vector_search(query, n, subject), self.bm25_search(query, n, subject)],
                k=n if mode == "hybrid_rerank" else k,
            )
            if mode == "hybrid":
                scored = fused
            else:
                scored = self.rerank(query, [d for d, _ in fused], k)

        # Copy so we never modify the chunks stored inside the index
        out = []
        for rank, (d, s) in enumerate(scored, start=1):
            meta = {**d.metadata, "rank": rank, "score": s}
            out.append(Document(page_content=d.page_content, metadata=meta))
        return out


# A single shared retriever, so the index and models load only once.
_retriever: StudyRetriever | None = None


def get_retriever() -> StudyRetriever:
    """Shared retriever for the command-line tools (not used by the web app)."""
    global _retriever
    if _retriever is None:
        r = StudyRetriever()
        if r.is_empty:
            raise RuntimeError("No index found. Index some PDFs first:  python -m ingest.ingest")
        _retriever = r
    return _retriever


def reset_retriever() -> None:
    """Call after indexing new PDFs so the next search sees them."""
    global _retriever
    _retriever = None


# ---------------------------------------------------------------------------
# Command-line test
# ---------------------------------------------------------------------------
def _show(docs: list[Document]) -> None:
    if not docs:
        print("  (no results)")
    for d in docs:
        m = d.metadata
        score = "" if m["score"] is None else f"score={m['score']:.3f}  "
        snippet = " ".join(d.page_content.split())[:110]
        print(f"  {m['rank']}. [{m['source']}, p.{m['page']}] ({m['subject']}) {score}\n     {snippet}...")


def main() -> None:
    ap = argparse.ArgumentParser(description="Test StudyRAG retrieval")
    ap.add_argument("question")
    ap.add_argument("--subject", help="only search this subject, e.g. ML")
    ap.add_argument("--mode", choices=MODES, help="default comes from config.py")
    ap.add_argument("--compare", action="store_true", help="show all three modes")
    args = ap.parse_args()

    try:
        r = get_retriever()
    except RuntimeError as e:
        print(e)
        return
    print(f"Index: {len(r.docs)} chunks, subjects: {', '.join(r.subjects())}\n")

    for mode in (MODES if args.compare else [args.mode or config.RETRIEVAL_MODE]):
        print(f"=== {mode} ===")
        _show(r.retrieve(args.question, subject=args.subject, mode=mode))
        print()


if __name__ == "__main__":
    main()
