"""
app.py
------
Streamlit front-end for the Personal AI Learning Assistant.

This is a pure HTTP CLIENT -- all actual logic (chunking, embedding, retrieval,
LLM calls, quiz generation/grading) lives in the FastAPI backend (main.py).
Streamlit just renders UI and calls the API, the same way any other frontend would.

Run the backend first:
    uvicorn main:app --reload --port 8000
Then run this:
    streamlit run app.py
"""

import os
import streamlit as st
import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Learning Assistant", page_icon="📚", layout="wide")


def init_session_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "quiz_id" not in st.session_state:
        st.session_state.quiz_id = None
    if "quiz_questions" not in st.session_state:
        st.session_state.quiz_questions = None
    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = {}
    if "quiz_result" not in st.session_state:
        st.session_state.quiz_result = None


init_session_state()


def api_get(path: str):
    return requests.get(f"{API_BASE_URL}{path}", timeout=30)


def api_post(path: str, json=None, files=None):
    return requests.post(f"{API_BASE_URL}{path}", json=json, files=files, timeout=60)


def api_delete(path: str):
    return requests.delete(f"{API_BASE_URL}{path}", timeout=30)


# ---------- Backend health check ----------

st.sidebar.title("📚 AI Learning Assistant")

try:
    status = api_get("/status")
    status.raise_for_status()
    total_chunks = status.json()["total_chunks"]
    backend_up = True
except requests.exceptions.RequestException:
    backend_up = False
    total_chunks = 0

if not backend_up:
    st.title("📚 Personal AI Learning Assistant")
    st.error(
        f"Can't reach the backend API at `{API_BASE_URL}`.\n\n"
        "Start it first with:\n```\nuvicorn main:app --reload --port 8000\n```"
    )
    st.stop()

# ---------- Sidebar: document upload ----------

st.sidebar.divider()
st.sidebar.subheader("Upload Study Material")
uploaded_files = st.sidebar.file_uploader(
    "PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True
)

if uploaded_files and st.sidebar.button("Ingest Documents", use_container_width=True):
    with st.sidebar:
        with st.spinner("Chunking + embedding via API..."):
            total_added = 0
            for f in uploaded_files:
                files = {"file": (f.name, f.getvalue())}
                resp = api_post("/ingest", files=files)
                if resp.status_code == 200:
                    total_added += resp.json()["chunks_added"]
                else:
                    st.error(f"Failed to ingest {f.name}: {resp.json().get('detail')}")
        st.success(f"Ingested {len(uploaded_files)} file(s) → {total_added} chunks added.")
        st.rerun()

st.sidebar.metric("Chunks in memory", total_chunks)

if st.sidebar.button("🗑️ Clear all documents", use_container_width=True):
    api_delete("/documents")
    st.session_state.chat_history = []
    st.session_state.quiz_id = None
    st.session_state.quiz_questions = None
    st.session_state.quiz_result = None
    st.sidebar.success("Cleared.")
    st.rerun()

# ---------- Main area: tabs ----------

tab_chat, tab_quiz = st.tabs(["💬 Ask Your Notes", "📝 Quiz Mode"])

# ----- Chat tab -----
with tab_chat:
    st.subheader("Ask a question about your study material")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources used"):
                    for s in msg["sources"]:
                        st.caption(f"**{s['source']}**: {s['snippet']}")

    user_q = st.chat_input("Ask something from your notes...")
    if user_q:
        st.session_state.chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if total_chunks == 0:
                    reply = "Please upload some study material first (sidebar)."
                    sources = []
                else:
                    resp = api_post("/ask", json={"question": user_q, "k": 4})
                    if resp.status_code == 200:
                        data = resp.json()
                        reply = data["answer"]
                        sources = data["sources"]
                    else:
                        reply = f"Error: {resp.json().get('detail', 'unknown error')}"
                        sources = []
                st.markdown(reply)
                if sources:
                    with st.expander("Sources used"):
                        for s in sources:
                            st.caption(f"**{s['source']}**: {s['snippet']}")

        st.session_state.chat_history.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )

# ----- Quiz tab -----
with tab_quiz:
    st.subheader("Generate a quiz from your material")

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input("Topic (e.g. 'CDC and metastability', 'RAID levels')")
    with col2:
        num_q = st.number_input("Questions", min_value=2, max_value=10, value=5)

    if st.button("Generate Quiz", type="primary"):
        if total_chunks == 0:
            st.warning("Upload documents first.")
        elif not topic:
            st.warning("Enter a topic to quiz yourself on.")
        else:
            with st.spinner("Generating quiz via API..."):
                resp = api_post("/quiz/generate", json={"topic": topic, "num_questions": int(num_q)})
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.quiz_id = data["quiz_id"]
                    st.session_state.quiz_questions = data["questions"]
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_result = None
                else:
                    st.error(f"Quiz generation failed: {resp.json().get('detail')}")

    if st.session_state.quiz_questions:
        st.divider()
        for i, q in enumerate(st.session_state.quiz_questions):
            st.markdown(f"**Q{i+1}. {q['question']}**")
            choice = st.radio(
                f"q_{i}",
                options=list(range(len(q["options"]))),
                format_func=lambda idx, opts=q["options"]: opts[idx],
                key=f"quiz_radio_{i}",
                label_visibility="collapsed",
                index=None,
            )
            st.session_state.quiz_answers[i] = choice

        if st.button("Submit Quiz"):
            answers = [
                st.session_state.quiz_answers.get(i)
                for i in range(len(st.session_state.quiz_questions))
            ]
            resp = api_post(
                "/quiz/grade",
                json={"quiz_id": st.session_state.quiz_id, "answers": answers},
            )
            if resp.status_code == 200:
                st.session_state.quiz_result = resp.json()
            else:
                st.error(f"Grading failed: {resp.json().get('detail')}")

    if st.session_state.quiz_result:
        r = st.session_state.quiz_result
        st.divider()
        st.subheader(f"Score: {r['score']}/{r['total']} ({r['percentage']}%)")
        for i, b in enumerate(r["breakdown"]):
            icon = "✅" if b["is_correct"] else "❌"
            with st.expander(f"{icon} Q{i+1}: {b['question']}"):
                st.write(f"Your answer: {b['your_answer']}")
                st.write(f"Correct answer: {b['correct_answer']}")
                st.caption(b["explanation"])
