import streamlit as st

from rag import corrective_rag

st.set_page_config(
    page_title="Corrective RAG",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Corrective RAG Assistant")

st.markdown(
    "Ask questions about your documents using Retrieval-Augmented Generation."
)

question = st.text_input(
    "Enter your question"
)

if st.button("Ask Question", use_container_width=True):

    if question.strip() == "":

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching documents..."):

            response = corrective_rag(question)

        st.success("Done!")

        st.subheader("Answer")

        st.write(response["answer"])

        st.divider()

        st.subheader("Query Information")

        st.write(f"**Original Question:** {response['question']}")

        st.write(f"**Query Rewritten:** {response['rewritten']}")

        if response["rewritten"]:

            st.write(
                f"**Rewritten Query:** {response['rewritten_query']}"
            )

        st.divider()

        st.subheader("Sources")

        if response["sources"]:

            for source in response["sources"]:

                page = source["page"]

                if page is None:

                    st.write(f"📄 {source['source']}")

                else:

                    st.write(
                        f"📄 {source['source']} (Page {page + 1})"
                    )

        else:

            st.info("No sources available.")

