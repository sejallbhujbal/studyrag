"""
ingest.py - Step 1: turn PDFs into a searchable FAISS index.

Pipeline for each PDF:
    1. Read every page with PyMuPDF          -> one Document per page
    2. Split pages into 800-char chunks       -> many small Documents
    3. Embed chunks with bge-small-en-v1.5    -> 384-number vectors
    4. Add vectors to FAISS and save to disk  -> data/index/

Every chunk carries metadata {source, page, subject, chunk_id}. That metadata
is what later lets us cite answers as [filename, p.X] and filter by subject.

Run from the project root:
    python -m ingest.ingest                       # everything in data/pdfs/
    python -m ingest.ingest notes.pdf --subject ML
    python -m ingest.ingest --rebuild             # wipe the index and start over
"""

import argparse
import hashlib
import json
import shutil
import sys
import warnings
from datetime import datetime

# Hide a harmless "langchain-community is being sunset" notice
warnings.filterwarnings("ignore", message=".*langchain-community.*")
from pathlib import Path

import pymupdf as fitz  # PyMuPDF (older tutorials write "import fitz")
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config

# ---------------------------------------------------------------------------
# Embedding model (loaded once, lazily, because loading takes a few seconds)
# ---------------------------------------------------------------------------
_embeddings = None


def get_embeddings():
    """Load bge-small once and reuse it. normalize=True makes inner product
    equal to cosine similarity, which is what FAISS will compare."""
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBED_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


# ---------------------------------------------------------------------------
# Manifest: a small JSON file remembering which PDFs are already indexed.
# Keyed by a hash of the file's bytes, so a renamed copy is still detected,
# and an edited file counts as new.
# ---------------------------------------------------------------------------
def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bytes_hash(data: bytes) -> str:
    """Same idea as file_hash, for an uploaded file held in memory."""
    return hashlib.sha256(data).hexdigest()


def load_manifest() -> dict:
    if config.MANIFEST_PATH.exists():
        return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def save_manifest(manifest: dict) -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Loading and chunking
# ---------------------------------------------------------------------------
def load_pdf(path: Path | str, subject: str, data: bytes | None = None) -> tuple[list[Document], int]:
    """Return (one Document per page that has text, total page count).
    Give either a file path, or a name plus `data` (the PDF's bytes, e.g. from
    a Streamlit upload). Raises ValueError for corrupt / password PDFs."""
    name = Path(path).name
    try:
        pdf = fitz.open(stream=data, filetype="pdf") if data is not None else fitz.open(path)
    except Exception as e:
        raise ValueError(f"could not open PDF ({e})") from e

    with pdf:
        if pdf.needs_pass:
            raise ValueError("PDF is password-protected")
        total = pdf.page_count
        pages = []
        for i, page in enumerate(pdf):
            text = page.get_text("text").strip()
            if not text:  # blank or scanned (image-only) page
                continue
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": name, "page": i + 1, "subject": subject},
                )
            )
    return pages, total


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    # tries to split on paragraphs first, then lines, then sentences, then words
    separators=["\n\n", "\n", ". ", " ", ""],
)


def split_pages(pages: list[Document], file_id: str = "") -> list[Document]:
    """Split page-Documents into chunks. Because we split each page on its own,
    a chunk never crosses a page boundary, so it has exactly one page number.
    file_id (start of the file hash) keeps chunk ids unique even when two
    different files have the same name."""
    chunks = _splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        prefix = file_id or c.metadata["source"]
        c.metadata["chunk_id"] = f"{prefix}::p{c.metadata['page']}::{i}"
    return chunks


def process_pdf(name: str, subject: str, data: bytes | None = None,
                path: Path | None = None, digest: str = "") -> tuple[dict, list[Document]]:
    """Load + chunk ONE pdf. Used by the command line AND the Streamlit upload.
    Returns (result dict, chunks). Never raises: errors go in the result."""
    res = {"file": name, "subject": subject, "pages": 0, "text_pages": 0,
           "chunks": 0, "status": "", "message": ""}
    try:
        pages, total = load_pdf(path or name, subject, data=data)
        res["pages"], res["text_pages"] = total, len(pages)
        if not pages:
            res.update(status="error",
                       message="no extractable text (empty or scanned PDF - needs OCR)")
            return res, []
        chunks = split_pages(pages, file_id=digest[:10])
        res.update(status="indexed", chunks=len(chunks))
        if len(pages) < total:
            res["message"] = f"{total - len(pages)} page(s) had no text and were skipped"
        return res, chunks
    except Exception as e:  # corrupt file, password, ...
        res.update(status="error", message=str(e))
        return res, []


# ---------------------------------------------------------------------------
# FAISS index on disk
# ---------------------------------------------------------------------------
def index_exists() -> bool:
    return (config.INDEX_DIR / "index.faiss").exists()


def load_index():
    """Load the saved index, or return None if nothing has been indexed yet."""
    if not index_exists():
        return None
    # FAISS stores the chunk texts in a pickle file. Pickle can run code when
    # loaded, so LangChain asks us to confirm. It's safe here because we
    # created this file ourselves - never load an index someone sent you.
    return FAISS.load_local(
        str(config.INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
    )


# ---------------------------------------------------------------------------
# Command-line indexing into the shared index on disk
# ---------------------------------------------------------------------------
def new_store(chunks: list[Document]):
    """Create a brand-new FAISS store from chunks (cosine similarity)."""
    return FAISS.from_documents(chunks, get_embeddings(),
                                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)


def ingest_files(items: list[tuple[Path, str]], verbose: bool = True) -> list[dict]:
    """Index a list of (pdf_path, subject) pairs into the SHARED index on disk
    (your sample notes). Visitors' uploads never come here - see main.py.

    Returns one result dict per file:
        {"file", "subject", "status": indexed|skipped|error, "pages", "text_pages", "chunks", "message"}
    """
    manifest = load_manifest()
    results, new_chunks, new_entries = [], [], {}

    for path, subject in items:
        try:
            digest = file_hash(path)
        except OSError as e:
            res = {"file": path.name, "subject": subject, "pages": 0, "text_pages": 0,
                   "chunks": 0, "status": "error", "message": str(e)}
            digest = None
        if digest is None:
            pass
        elif digest in manifest or digest in new_entries:
            prev = manifest.get(digest) or new_entries[digest]
            res = {"file": path.name, "subject": subject, "pages": prev["pages"],
                   "text_pages": 0, "chunks": prev["chunks"], "status": "skipped",
                   "message": "already indexed"}
        else:
            res, chunks = process_pdf(path.name, subject, path=path, digest=digest)
            if chunks:
                for c in chunks:
                    c.metadata["owner"] = "sample"   # shared notes, visible to everyone
                new_chunks.extend(chunks)
                new_entries[digest] = {
                    "file": path.name, "subject": subject, "pages": res["pages"],
                    "chunks": len(chunks),
                    "indexed_at": datetime.now().isoformat(timespec="seconds"),
                }

        results.append(res)
        if verbose:
            _print_result(res)

    # Embed + save only once, after all files, so it's fast and the index and
    # manifest can't get out of sync if one file fails halfway.
    if new_chunks:
        if verbose:
            print(f"\nEmbedding {len(new_chunks)} chunks (first run downloads the model)...")
        store = load_index()
        if store is None:
            store = new_store(new_chunks)
        else:
            store.add_documents(new_chunks)
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        store.save_local(str(config.INDEX_DIR))
        manifest.update(new_entries)
        save_manifest(manifest)  # saved AFTER the index, on purpose

    if verbose:
        _print_summary(results, manifest)
    return results


def _print_result(r: dict) -> None:
    icon = {"indexed": "OK  ", "skipped": "SKIP", "error": "ERR "}[r["status"]]
    line = f"[{icon}] {r['file']} [{r['subject']}]: "
    if r["status"] == "error" and not r["pages"]:
        line += r["message"]
    else:
        line += f"{r['pages']} pages, {r['chunks']} chunks"
        if r["message"]:
            line += f"  ({r['message']})"
    print(line)


def _print_summary(results: list[dict], manifest: dict) -> None:
    n = {s: sum(r["status"] == s for r in results) for s in ("indexed", "skipped", "error")}
    print(f"\nDone: {n['indexed']} indexed, {n['skipped']} skipped, {n['error']} failed.")
    total_chunks = sum(e["chunks"] for e in manifest.values())
    print(f"Index now holds {len(manifest)} file(s), {total_chunks} chunks -> {config.INDEX_DIR}")


def collect_pdfs(paths: list[str], subject: str | None) -> list[tuple[Path, str]]:
    """Find PDFs to index. With no paths, scan data/pdfs/. The subject comes
    from --subject, otherwise from the PDF's folder name (data/pdfs/ML/x.pdf -> ML)."""
    targets = [Path(p) for p in paths] if paths else [config.PDF_DIR]
    items = []
    for t in targets:
        if t.is_dir():
            files = sorted(t.rglob("*.pdf")) + sorted(t.rglob("*.PDF"))
        elif t.is_file():
            files = [t]
        else:
            print(f"Warning: {t} not found, skipping")
            continue
        for f in files:
            tag = subject or (f.parent.name if f.parent != config.PDF_DIR else config.DEFAULT_SUBJECT)
            items.append((f, tag))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Index PDFs into the StudyRAG FAISS index")
    ap.add_argument("paths", nargs="*", help="PDF files or folders (default: data/pdfs/)")
    ap.add_argument("--subject", help="subject tag for all given files, e.g. ML")
    ap.add_argument("--rebuild", action="store_true", help="delete the index and re-index everything")
    args = ap.parse_args()

    if args.rebuild and config.INDEX_DIR.exists():
        shutil.rmtree(config.INDEX_DIR)
        print("Old index deleted.")

    items = collect_pdfs(args.paths, args.subject)
    if not items:
        print(f"No PDFs found. Put them in {config.PDF_DIR}/<SUBJECT>/ or pass a path.")
        sys.exit(1)
    ingest_files(items)


if __name__ == "__main__":
    main()
