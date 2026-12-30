"""Streamlit front-end:  streamlit run src/rag_chatbot/ui/app.py"""

from __future__ import annotations

import uuid

import streamlit as st

from rag_chatbot.config import get_settings
from rag_chatbot.errors import RagError
from rag_chatbot.service import get_service

st.set_page_config(page_title="Enterprise PDF Chatbot", page_icon="📚", layout="wide")


def show_citations(citations) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            st.markdown(f"**[{c.n}] {c.filename} — page {c.page}**")
            st.caption(c.snippet + "…")


def main() -> None:
    settings = get_settings()
    st.title("📚 Enterprise PDF Chatbot")
    st.caption("Hybrid search · reranking · grounded answers with page citations")

    problems = settings.missing_credentials()
    if problems:
        st.error("Missing configuration:\n\n" + "\n".join(f"- {p}" for p in problems))
        return
    try:
        service = get_service()
    except RagError as exc:
        st.error(str(exc))
        return

    st.session_state.setdefault("session_id", uuid.uuid4().hex)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("uploader_key", 0)

    with st.sidebar:
        if settings.demo_mode:
            st.info(
                "Demo mode: retrieval is real, but answers are extractive quotes "
                "(no LLM, no API calls)."
            )
        st.header("Documents")
        files = st.file_uploader(
            "Upload PDFs",
            type="pdf",
            accept_multiple_files=True,
            key=f"uploader_{st.session_state['uploader_key']}",
        )
        if files and st.button("Ingest", type="primary", use_container_width=True):
            for f in files:
                try:
                    with st.spinner(f"Indexing {f.name}…"):
                        info = service.ingest_pdf(f.name, f.getvalue())
                    st.success(f"{info.filename}: {info.pages} pages, {info.chunks} chunks")
                except RagError as exc:
                    st.error(f"{f.name}: {exc}")
            st.session_state["uploader_key"] += 1
            st.rerun()

        docs = service.list_documents()
        selected: list[str] = []
        if docs:
            st.caption("Tick documents to restrict search (none = search all).")
        for d in docs:
            cols = st.columns([5, 1])
            if cols[0].checkbox(f"{d.filename} ({d.pages}p)", key=f"sel_{d.doc_id}"):
                selected.append(d.doc_id)
            if cols[1].button("🗑", key=f"del_{d.doc_id}", help="Delete document"):
                service.delete_document(d.doc_id)
                st.rerun()
        if st.button("Clear conversation", use_container_width=True):
            service.reset_session(st.session_state["session_id"])
            st.session_state["messages"] = []
            st.rerun()

    tab_chat, tab_sum, tab_cmp = st.tabs(["💬 Chat", "📝 Summarize", "⚖️ Compare"])

    with tab_chat:
        for m in st.session_state["messages"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                show_citations(m.get("citations"))
        if prompt := st.chat_input("Ask a question about your documents"):
            st.session_state["messages"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Searching and reading…"):
                        ans = service.ask(prompt, st.session_state["session_id"], selected or None)
                    st.markdown(ans.answer)
                    show_citations(ans.citations)
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": ans.answer, "citations": ans.citations}
                    )
                except RagError as exc:
                    st.error(str(exc))

    with tab_sum:
        if not docs:
            st.info("Upload a document first.")
        else:
            choice = st.selectbox("Document", docs, format_func=lambda d: d.filename)
            if st.button("Summarize"):
                with st.spinner("Summarizing…"):
                    st.markdown(service.summarize(choice.doc_id))

    with tab_cmp:
        if len(docs) < 2:
            st.info("Upload at least two documents to compare them.")
        else:
            picks = st.multiselect("Documents", docs, format_func=lambda d: d.filename)
            aspect = st.text_input("What should I compare?", placeholder="e.g. password rules")
            if st.button("Compare", disabled=len(picks) < 2 or len(aspect) < 2):
                try:
                    with st.spinner("Comparing…"):
                        res = service.compare([d.doc_id for d in picks], aspect)
                    st.markdown(res.answer)
                    show_citations(res.citations)
                except RagError as exc:
                    st.error(str(exc))


main()
