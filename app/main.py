"""
main.py - Step 6: the StudyRAG web app (Streamlit).

Run from the project root:
    streamlit run app/main.py

How Streamlit works (important!):
    Every time the user clicks or types, Streamlit re-runs this WHOLE file
    from top to bottom. Anything that must survive a re-run (chat history,
    the visitor's own notes) is kept in st.session_state, a dictionary that
    belongs to one browser tab. Things that are expensive and the same for
    everyone (the AI models) are loaded once with @st.cache_resource.

Privacy design ("option 3"):
    - Sample notes = the index on disk, built with `python -m ingest.ingest`.
      Every visitor starts with a copy of them.
    - A visitor's uploads are added ONLY to their own copy, in memory.
      Nothing is written to disk; it's gone when they close the tab.
"""

import sys
import warnings
from pathlib import Path

# Streamlit runs this file directly, so make "from app import ..." work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", message=".*langchain-community.*")

import streamlit as st

from app import config
from app.quiz import LETTERS, generate_quiz, score_quiz
from app.rag import answer_question
from app.retriever import StudyRetriever, get_reranker
from ingest.ingest import bytes_hash, get_embeddings, process_pdf

st.set_page_config(page_title="StudyRAG", page_icon="📚", layout="wide")


# ---------------------------------------------------------------------------
# One-time setup
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading AI models (first start only, ~1 min)...")
def load_models() -> bool:
    """Load the embedding model and reranker once for ALL visitors."""
    get_embeddings()
    get_reranker()
    return True


def init_session() -> None:
    """Create this visitor's private state the first time the page loads."""
    if "retriever" not in st.session_state:
        st.session_state.retriever = StudyRetriever()   # copy of the sample notes
        st.session_state.messages = []      # chat: {"role", "content", "sources"}
        st.session_state.uploaded = {}      # file hash -> file name (this visitor)


def groq_key_ok() -> bool:
    try:
        config.get_groq_api_key()
        return True
    except RuntimeError:
        return False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
MARK_OPTIONS = {"Normal": None, "2 marks": 2, "5 marks": 5, "10 marks": 10}


def sidebar() -> tuple[str | None, int | None]:
    """Draw the sidebar. Returns (subject filter or None, exam marks or None)."""
    r: StudyRetriever = st.session_state.retriever

    with st.sidebar:
        st.title("📚 StudyRAG")
        st.caption("Ask questions about your notes. Every answer cites file and page.")

        # ---- Add your own notes ----
        st.subheader("Add your notes")
        choice = st.selectbox("Subject", config.SUBJECTS + ["Other..."])
        subject = choice
        if choice == "Other...":
            subject = st.text_input("Subject name", placeholder="e.g. OS").strip() or "General"

        files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
        if st.button("Index", type="primary", use_container_width=True, disabled=not files):
            index_uploads(files, subject)

        st.caption("🔒 Your uploads stay private to this browser tab and are deleted "
                   "when you close it. Text from your notes is sent to Groq to "
                   "generate answers.")

        st.divider()

        # ---- Search settings ----
        st.subheader("Search")
        subjects = r.subjects()
        pick = st.selectbox("Subject filter", ["All subjects"] + subjects)
        subject_filter = None if pick == "All subjects" else pick

        # ---- Exam mode (Step 4) ----
        style = st.radio("Answer style (exam mode)", list(MARK_OPTIONS), horizontal=True,
                         help="2 marks: short definition · 5 marks: key points + example · "
                              "10 marks: intro, detailed points, diagram, conclusion")
        marks = MARK_OPTIONS[style]

        # ---- What's loaded ----
        with st.expander("Notes loaded", expanded=False):
            summ = r.summary()
            if not summ:
                st.write("No notes yet.")
            for (owner, subj), info in sorted(summ.items()):
                who = "Sample" if owner == "sample" else "Yours"
                st.write(f"**{subj}** · {who}: {len(info['files'])} file(s), {info['chunks']} chunks")

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return subject_filter, marks


def index_uploads(files, subject: str) -> None:
    """Process uploaded PDFs and add them to THIS visitor's retriever."""
    r: StudyRetriever = st.session_state.retriever
    done = st.session_state.uploaded
    all_chunks = []

    for f in files:
        data = f.getvalue()
        size_mb = len(data) / 1_048_576
        digest = bytes_hash(data)

        if digest in done:
            st.sidebar.info(f"{f.name}: already indexed")
            continue
        if size_mb > config.MAX_UPLOAD_MB:
            st.sidebar.error(f"{f.name}: too big ({size_mb:.0f} MB, max {config.MAX_UPLOAD_MB} MB)")
            continue
        if len(done) >= config.MAX_UPLOADS_PER_SESSION:
            st.sidebar.error(f"Upload limit reached ({config.MAX_UPLOADS_PER_SESSION} files).")
            break

        res, chunks = process_pdf(f.name, subject, data=data, digest=digest)
        if res["status"] == "error":
            st.sidebar.error(f"{f.name}: {res['message']}")
            continue
        for c in chunks:
            c.metadata["owner"] = "you"
        all_chunks.extend(chunks)
        done[digest] = f.name
        msg = f"{f.name}: {res['pages']} pages, {res['chunks']} chunks"
        if res["message"]:
            msg += f" ({res['message']})"
        st.sidebar.success(msg)

    if all_chunks:
        with st.sidebar:
            with st.spinner(f"Embedding {len(all_chunks)} chunks..."):
                r.add_documents(all_chunks)


# ---------------------------------------------------------------------------
# Ask tab
# ---------------------------------------------------------------------------
def show_sources(sources) -> None:
    """Expandable list of the chunks the answer was based on."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for d in sources:
            m = d.metadata
            tag = "your upload" if m.get("owner") == "you" else "sample notes"
            score = "" if m.get("score") is None else f" · relevance {m['score']:.2f}"
            st.markdown(f"**{m['rank']}. {m['source']}, p.{m['page']}** · {m['subject']} · {tag}{score}")
            text = " ".join(d.page_content.split())
            st.caption(text[:500] + ("..." if len(text) > 500 else ""))


def chat_history_pairs() -> list[tuple[str, str]]:
    """(question, answer) pairs from the chat, for follow-up questions."""
    msgs, pairs = st.session_state.messages, []
    for i in range(len(msgs) - 1):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))
    return pairs


def ask_tab(subject_filter: str | None, marks: int | None) -> None:
    r: StudyRetriever = st.session_state.retriever

    if r.is_empty:
        st.info("👈 No notes loaded yet. Upload a PDF in the sidebar and click **Index**.")
    if not groq_key_ok():
        st.error("The Groq API key is missing, so answers can't be generated. "
                 "Add GROQ_API_KEY to your .env file (or the Space's secrets).")

    # Replay the conversation so far
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("marks"):
                st.caption(f"{msg['marks']}-mark answer")
            st.markdown(msg["content"])
            show_sources(msg.get("sources"))

    scope = subject_filter or "all subjects"
    style = f", {marks}-mark answer" if marks else ""
    question = st.chat_input(f"Ask about your notes ({scope}{style})...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if marks:
            st.caption(f"{marks}-mark answer")
        with st.spinner("Searching your notes..."):
            try:
                res = answer_question(
                    question, subject=subject_filter, marks=marks,
                    history=chat_history_pairs()[-3:], retriever=r,
                )
                content, sources = res["answer"], res["sources"] if res["found"] else []
            except RuntimeError as e:   # missing key, rate limit, network...
                content, sources = f"⚠️ {e}", []
        st.markdown(content)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": content, "sources": sources, "marks": marks})


# ---------------------------------------------------------------------------
# Quiz tab (Step 5)
# ---------------------------------------------------------------------------
def quiz_tab() -> None:
    r: StudyRetriever = st.session_state.retriever
    if r.is_empty:
        st.info("👈 Upload some notes first, then come back for a quiz.")
        return

    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    subject = c1.selectbox("Quiz subject", r.subjects(), key="quiz_subject")
    n = c2.slider("Number of questions", 3, 10, 5, key="quiz_n")
    if c3.button("Generate", type="primary", use_container_width=True):
        with st.spinner(f"Writing {n} questions from your {subject} notes..."):
            try:
                qs = generate_quiz(r, subject, n)
            except RuntimeError as e:
                st.error(str(e))
                return
        st.session_state.quiz = {"questions": qs, "answers": None, "subject": subject}
        for key in [k for k in st.session_state if str(k).startswith("quiz_q_")]:
            del st.session_state[key]   # clear the previous quiz's choices

    quiz = st.session_state.get("quiz")
    if not quiz:
        st.caption("Pick a subject and click **Generate**. Questions come from random "
                   "parts of your notes, so every quiz is different.")
        return

    qs = quiz["questions"]
    st.divider()

    # ---- Answering ----
    if quiz["answers"] is None:
        with st.form("quiz_form"):
            for i, q in enumerate(qs):
                st.markdown(f"**Q{i + 1}. {q['question']}**")
                st.radio(f"Q{i + 1}", [f"{L}. {o}" for L, o in zip(LETTERS, q["options"])],
                         index=None, key=f"quiz_q_{i}", label_visibility="collapsed")
            if st.form_submit_button("Submit answers", type="primary"):
                quiz["answers"] = [
                    (st.session_state.get(f"quiz_q_{i}") or "")[:1] or None
                    for i in range(len(qs))
                ]
                st.rerun()
        return

    # ---- Results ----
    score = score_quiz(qs, quiz["answers"])
    pct = round(100 * score / len(qs))
    st.subheader(f"Score: {score} / {len(qs)} ({pct}%)")
    st.progress(score / len(qs))
    for i, (q, a) in enumerate(zip(qs, quiz["answers"])):
        ok = a == q["answer"]
        correct = f"{q['answer']}. {q['options'][LETTERS.index(q['answer'])]}"
        st.markdown(f"{'✅' if ok else '❌'} **Q{i + 1}. {q['question']}**")
        if not ok:
            yours = "skipped" if a is None else f"{a}. {q['options'][LETTERS.index(a)]}"
            st.markdown(f"Your answer: {yours}  \nCorrect answer: **{correct}**")
        else:
            st.markdown(f"Correct answer: **{correct}**")
        st.caption(f"{q['explanation']}  ·  Source: {q['source']}")
    if st.button("Try another quiz"):
        st.session_state.quiz = None
        st.rerun()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main() -> None:
    load_models()
    init_session()
    subject_filter, marks = sidebar()

    tab_ask, tab_quiz = st.tabs(["💬 Ask", "📝 Quiz"])
    with tab_ask:
        ask_tab(subject_filter, marks)
    with tab_quiz:
        quiz_tab()


main()
