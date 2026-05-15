# app/ui/streamlit_app.py
import streamlit as st
import requests

API_BASE = "http://localhost:8000/api"


def render_sidebar():
    with st.sidebar:
        st.title("⚙️ System Status")

        try:
            res  = requests.get(f"{API_BASE}/health", timeout=3)
            data = res.json()
            st.markdown("**Services**")
            st.write("🟢 API" if res.ok else "🔴 API")
            st.write("🟢 Redis"    if data.get("redis")  else "🔴 Redis (disabled)")
            st.write("🟢 ChromaDB" if data.get("chroma") else "🔴 ChromaDB")
            st.metric("Chunks indexed", data.get("chunks_indexed", 0))
        except Exception:
            st.error("API not reachable. Is the server running?")

        st.divider()

        if st.button("🗑️ Clear cache", use_container_width=True):
            try:
                res = requests.delete(f"{API_BASE}/cache", timeout=3)
                st.success(f"Cache cleared — {res.json().get('keys_deleted', 0)} keys removed.")
            except Exception as e:
                st.error(f"Failed: {e}")


def render_upload_section():
    st.subheader("📂 Upload Documents")

    uploaded = st.file_uploader(
        "Upload PDF, DOCX or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if uploaded and st.button("Upload & Index", type="primary"):
        with st.spinner("Uploading and indexing... this may take a few minutes on CPU."):
            files = [
                ("files", (f.name, f.getvalue(), f.type))
                for f in uploaded
            ]
            try:
                res  = requests.post(f"{API_BASE}/upload", files=files, timeout=600)
                data = res.json()
                if res.ok:
                    st.success(
                        f"✅ {data['message']} "
                        f"({data['chunk_count']} chunks created)"
                    )
                else:
                    st.error(f"Upload failed: {data.get('detail', 'Unknown error')}")
            except requests.exceptions.Timeout:
                st.warning(
                    "⚠️ Request timed out on the UI side, but indexing may still be "
                    "running on the server. Check the terminal — if you see "
                    "'BM25 index saved', the upload succeeded. You can now ask questions."
                )
            except Exception as e:
                st.error(f"Upload error: {e}")


def render_query_section():
    st.subheader("💬 Ask a Question")

    # ── Session state to hold query + response ────────────────────────────────
    if "query_input"    not in st.session_state:
        st.session_state.query_input    = ""
    if "last_response"  not in st.session_state:
        st.session_state.last_response  = None
    if "show_response"  not in st.session_state:
        st.session_state.show_response  = False

    # ── Query input ───────────────────────────────────────────────────────────
    query = st.text_input(
        "Enter your question",
        placeholder="What are the main findings in the document?",
        value=st.session_state.query_input,
        key="query_box",
    )

    col1, col2 = st.columns([1, 5])

    with col1:
        if st.button("Ask", type="primary", use_container_width=True):
            if not query.strip():
                st.warning("Please enter a question.")
            else:
                st.session_state.query_input   = query
                st.session_state.show_response = False
                st.session_state.last_response = None

                with st.spinner("Thinking..."):
                    try:
                        res  = requests.post(
                            f"{API_BASE}/query",
                            json={"query": query},
                            timeout=600,
                        )
                        data = res.json()
                        if res.ok:
                            st.session_state.last_response  = data
                            st.session_state.show_response  = True
                        else:
                            st.error(f"Query failed: {data.get('detail', 'Unknown error')}")
                    except Exception as e:
                        st.error(f"Query error: {e}")

    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            # Clear everything — input, response, state
            st.session_state.query_input   = ""
            st.session_state.last_response = None
            st.session_state.show_response = False
            st.rerun()

    # ── Show response only if we have one and haven't cleared ─────────────────
    if st.session_state.show_response and st.session_state.last_response:
        st.divider()
        render_response(st.session_state.last_response)


def render_response(response: dict):
    if response.get("cached"):
        st.info("⚡ Served from cache")

    if response["query"] != response["rewritten_query"]:
        with st.expander("🔄 Rewritten query"):
            st.write(response["rewritten_query"])

    st.markdown("### Answer")
    st.write(response["answer"])

    render_eval_badge(response["evaluation"])

    if response.get("sources"):
        st.markdown("### Sources")
        render_source_cards(response["sources"])


def render_eval_badge(evaluation: dict):
    gate   = evaluation.get("gate", "pass")
    colour = {"pass": "🟢", "warn": "🟡", "fail": "🔴"}.get(gate, "⚪")

    st.markdown(f"**Evaluation: {colour} {gate.upper()}**")
    st.caption(evaluation.get("gate_reason", ""))

    cols = st.columns(4)
    cols[0].metric("Confidence",        f"{evaluation['confidence_score']:.0%}")
    cols[1].metric("Faithfulness",      f"{evaluation['faithfulness']:.0%}")
    cols[2].metric("Answer relevance",  f"{evaluation['answer_relevance']:.0%}")
    cols[3].metric("Context precision", f"{evaluation['context_precision']:.0%}")

    st.progress(
        evaluation["overall_score"],
        text=f"Overall: {evaluation['overall_score']:.0%}"
    )


def render_source_cards(sources: list[dict]):
    for i, source in enumerate(sources, start=1):
        page_info = f"Page {source['page']}" if source.get("page") else "No page"
        score     = source.get("reranker_score", 0)

        with st.expander(
            f"[{i}] {source['filename']} — {page_info} "
            f"(relevance: {score:.0%})"
        ):
            st.markdown(f"**File:** `{source['filename']}`")
            st.markdown(f"**Page:** {page_info}")
            st.markdown(f"**Relevance score:** {score:.4f}")
            st.divider()
            st.text(source["chunk_text"])


def main():
    st.set_page_config(
        page_title = "Advanced RAG",
        page_icon  = "🔍",
        layout     = "wide",
    )

    render_sidebar()

    st.title("🔍 Advanced RAG — Document Q&A")
    st.caption("Upload documents and ask questions. Powered by BGE-M3 + Azure OpenAI.")

    st.divider()
    render_upload_section()
    st.divider()
    render_query_section()


if __name__ == "__main__":
    main()