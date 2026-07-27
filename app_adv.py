"""
Corrective RAG — Streamlit Frontend
------------------------------------
UI/UX layer only. All retrieval, evaluation, query-rewriting, and answer
generation logic lives in `rag.corrective_rag` and is never modified here.
"""

import streamlit as st

from rag import corrective_rag


# ------------------------------------------------------------------ #
# Page configuration
# ------------------------------------------------------------------ #

st.set_page_config(
    page_title="Corrective RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


EXAMPLE_QUESTIONS = [
    "How can students pay tuition fees?",
    "Is there an installment plan for tuition payments?",
    "Where can I study?",
    "How can I borrow books from the library?",
    "Does the university provide free laptops?",
    "How can I pay tuition and who should I contact if I have payment issues?",
]


# ------------------------------------------------------------------ #
# Session state
# ------------------------------------------------------------------ #

def init_session_state():
    defaults = {
        "question_input": "",
        "response": None,
        "submitted_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_all():
    st.session_state["question_input"] = ""
    st.session_state["response"] = None
    st.session_state["submitted_question"] = None


def use_example(question: str):
    st.session_state["question_input"] = question


# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #

def render_sidebar():
    with st.sidebar:
        st.markdown("## 📚 Corrective RAG")
        st.caption("Retrieval-Augmented Generation, with a self-correction step.")

        st.divider()

        st.markdown("### 🧩 About the Project")
        st.write(
            "This project demonstrates a Corrective Retrieval-Augmented "
            "Generation pipeline that evaluates retrieval quality before "
            "generating answers, improving grounding and reducing "
            "hallucinations."
        )

        st.divider()

        st.markdown("### 🛠️ Technologies Used")
        st.markdown(
            "- **LangChain**\n"
            "- **Google Gemini**\n"
            "- **HuggingFace Embeddings**\n"
            "- **ChromaDB**\n"
            "- **Streamlit**"
        )

        st.divider()

        st.markdown("### 🔄 Corrective RAG Workflow")
        st.markdown(
            "1. Retrieve documents\n"
            "2. Evaluate context quality\n"
            "3. Rewrite query if weak\n"
            "4. Retrieve again if needed\n"
            "5. Generate grounded answer"
        )

        st.divider()
        st.caption("Built as a portfolio / graduation project.")


# ------------------------------------------------------------------ #
# Hero section
# ------------------------------------------------------------------ #

def render_hero():
    st.markdown(
        "<h1 style='text-align:center; margin-bottom:0;'>📚 Corrective RAG Assistant</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center; color:gray; margin-top:4px;'>"
        "Ask questions about your university documents — answered only from "
        "verified, retrieved context."
        "</p>",
        unsafe_allow_html=True,
    )

    st.divider()

    with st.container(border=True):
        st.markdown("#### What is Corrective RAG?")
        st.write(
            "**Corrective Retrieval-Augmented Generation (Corrective RAG)** "
            "is a technique that adds a self-checking step to a standard "
            "RAG pipeline. Instead of blindly trusting whatever gets "
            "retrieved, the system evaluates it first."
        )

        cols = st.columns(3)
        with cols[0]:
            st.info("🔍 **Retrieves** relevant documents for your question.")
            st.info("📝 **Rewrites** the query if the retrieval was weak.")
        with cols[1]:
            st.info("✅ **Evaluates** the quality of the retrieved context.")
            st.info("🔁 **Retrieves again** using the improved query.")
        with cols[2]:
            st.info("💬 **Generates** answers only from verified context.")
            st.info("🛡️ **Reduces hallucinations** by grounding every answer.")

    st.write("")


# ------------------------------------------------------------------ #
# Example questions
# ------------------------------------------------------------------ #

def render_examples():
    with st.expander("💡 Example Questions — click to try one"):
        st.caption("Click a question to load it into the input box below.")
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            cols = st.columns([0.9, 0.1])
            with cols[0]:
                st.code(q, language=None)
            with cols[1]:
                st.button("Use", key=f"example_{i}", on_click=use_example, args=(q,))


# ------------------------------------------------------------------ #
# Input area
# ------------------------------------------------------------------ #

def render_input():
    st.markdown("#### Ask Your Question")

    st.text_input(
        "Your question",
        key="question_input",
        placeholder="Ask anything about the university documents...",
        label_visibility="collapsed",
    )
    st.caption(
        "🛈 The assistant only answers using content from the uploaded "
        "documents — it will not make things up."
    )

    col1, col2 = st.columns([0.8, 0.2])
    with col1:
        ask_clicked = st.button("🚀 Ask Question", use_container_width=True, type="primary")
    with col2:
        st.button("🧹 Clear", use_container_width=True, on_click=clear_all)

    return ask_clicked


# ------------------------------------------------------------------ #
# Pipeline status
# ------------------------------------------------------------------ #

def render_pipeline_status(response: dict):
    st.markdown("#### 🔄 Pipeline Status")

    rewritten = bool(response.get("rewritten"))

    steps = [
        ("✅ Retrieved documents", True),
        ("✅ Context evaluated", True),
        ("✅ Query rewritten", rewritten),
        ("✅ Retrieved again", rewritten),
        ("✅ Answer generated", True),
    ]

    cols = st.columns(len(steps))
    for col, (label, done) in zip(cols, steps):
        with col:
            if done:
                st.success(label.replace("✅ ", ""), icon="✅")
            else:
                st.caption(f"⏭️ {label.replace('✅ ', '')} (skipped)")


# ------------------------------------------------------------------ #
# Query information card
# ------------------------------------------------------------------ #

def render_query_info(response: dict):
    st.markdown("#### 🧠 Query Information")

    with st.container(border=True):
        st.markdown(f"**❓ Original Question:** {response.get('question', '')}")

        if response.get("rewritten"):
            st.markdown("**♻️ Query Rewritten:** Yes")
            st.markdown(f"**✏️ Rewritten Query:** {response.get('rewritten_query', '')}")
        else:
            st.markdown("**♻️ Query Rewritten:** No")


# ------------------------------------------------------------------ #
# Answer section
# ------------------------------------------------------------------ #

def render_answer(response: dict):
    st.markdown("#### 💬 Answer")

    answer = response.get("answer")

    if answer:
        with st.container(border=True):
            st.success(answer, icon="✅")
    else:
        st.warning("No answer could be generated from the available context.", icon="⚠️")


# ------------------------------------------------------------------ #
# Sources section
# ------------------------------------------------------------------ #

def render_sources(response: dict):
    st.markdown("#### 📎 Sources")

    sources = response.get("sources") or []

    if not sources:
        st.info("No sources available.")
        return

    seen = set()
    unique_sources = []
    for source in sources:
        key = (source.get("source"), source.get("page"))
        if key not in seen:
            seen.add(key)
            unique_sources.append(source)

    cols = st.columns(2)
    for i, source in enumerate(unique_sources):
        page = source.get("page")
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f"📄 **{source.get('source', 'Unknown source')}**")
                if page is not None:
                    st.caption(f"Page {page + 1}")


# ------------------------------------------------------------------ #
# Footer
# ------------------------------------------------------------------ #

def render_footer():
    st.divider()
    st.markdown(
        "<div style='text-align:center; color:gray; font-size:0.85em;'>"
        "📚 <b>Corrective RAG System</b><br>"
        "Built with Streamlit, LangChain, ChromaDB, HuggingFace Embeddings, "
        "and Google Gemini."
        "</div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    init_session_state()
    render_sidebar()
    render_hero()
    render_examples()

    ask_clicked = render_input()

    if ask_clicked:
        question = st.session_state["question_input"].strip()

        if not question:
            st.warning("Please enter a question.", icon="⚠️")
            st.session_state["response"] = None
        else:
            progress_messages = [
                "🔍 Searching documents...",
                "✅ Evaluating retrieved context...",
                "💬 Generating answer...",
            ]
            with st.spinner(progress_messages[0]):
                response = corrective_rag(question)

            st.session_state["response"] = response
            st.session_state["submitted_question"] = question

    response = st.session_state.get("response")

    if response is not None:
        st.divider()
        render_answer(response)
        st.divider()
        render_pipeline_status(response)
        st.divider()
        render_query_info(response)
        st.divider()
        render_sources(response)

    render_footer()


if __name__ == "__main__":
    main()
