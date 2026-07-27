# ==========================================================
# Import Required Libraries
# ==========================================================

import os
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader
)

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================================
# Load All Supported Documents from the DATA Directory
# ==========================================================

DATA_PATH = "DATA"

def load_documents(data_path):

    documents = []

    for root, dirs, files in os.walk(data_path):

        for file in files:

            file_path = os.path.join(root, file)

            if file.endswith(".pdf"):

                loader = PyPDFLoader(file_path)

            elif file.endswith(".docx"):

                loader = Docx2txtLoader(file_path)

            elif file.endswith(".txt"):

                loader = TextLoader(
                    file_path,
                    encoding="utf-8"
                )

            elif file.endswith(".csv"):

                loader = CSVLoader(
                    file_path,
                    encoding="utf-8"
                )

            else:
                continue

            documents.extend(loader.load())

    return documents


documents = load_documents(DATA_PATH)

# ==========================================================
# Clean Extracted Document Text
# Removes unnecessary formatting and normalizes whitespace
# ==========================================================

def clean_text(text):

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Replace non-breaking spaces from PDF extraction
    text = text.replace("\xa0", " ")

    # Remove markdown bold/italic markers
    text = re.sub(r"\*{1,3}", "", text)

    # Normalize bullet points
    text = re.sub(r"^\s*[-*•]\s*", "- ", text, flags=re.MULTILINE)

    # Replace multiple spaces with a single space
    text = re.sub(r"[ ]+", " ", text)

    # Remove spaces before punctuation
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    # Replace multiple newlines with maximum two
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading/trailing whitespace
    text = text.strip()

    return text


for doc in documents:
    doc.page_content = clean_text(doc.page_content)

# ==========================================================
# Split Documents into Overlapping Chunks
# Improves retrieval quality for semantic search
# ==========================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150,
    length_function=len,
    separators=[
        "\n\n",
        "\n",
        " ",
        ""
    ]
)

chunks = text_splitter.split_documents(documents=documents)

# ==========================================================
# Load Sentence Transformer Embedding Model
# ==========================================================

embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# ==========================================================
# Create and Persist the Chroma Vector Database
# ==========================================================

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 6
    }
)

# ==========================================================
# Retrieve Relevant Documents
# ==========================================================

def retrieve_documents(query, retriever):

    return retriever.invoke(query)


def display_retrieved_documents(documents):

    for i, doc in enumerate(documents, start=1):

        print("=" * 80)
        print(f"Result {i}")

        print(f"\nSource : {doc.metadata.get('source')}")

        if "page" in doc.metadata:
            print(f"Page   : {doc.metadata['page']}")

        print("\nContent:\n")
        print(doc.page_content[:500])
        print()



# ==========================================================
# Prompt for Evaluating Retrieved Context
# Determines whether the retrieved documents
# contain enough information to answer the question
# ==========================================================

context_evaluator_prompt = PromptTemplate(
    template="""
You are an expert retrieval evaluator.

Your job is NOT to answer the question.

Your job is only to decide whether the retrieved context contains enough information to reasonably answer the user's question.

Question:
{question}

Retrieved Context:
{context}

Evaluation Rules:

- Return "Relevant" if the context contains information that can answer the question, even if the answer is not perfectly complete.

- Return "Not Relevant" only if the context is unrelated or clearly does not contain the information needed.

Answer with only one word:

Relevant

or

Not Relevant
""",
    input_variables=["question", "context"]
)

def format_context(documents):

    return "\n\n".join(
        doc.page_content
        for doc in documents
    )

# os.environ["GOOGLE_API_KEY"] = 'your API'

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

context_evaluator = (
    context_evaluator_prompt
    | llm
    | StrOutputParser()
)

def evaluate_context(question, retrieved_docs):

    context = format_context(retrieved_docs)

    decision = context_evaluator.invoke({
        "question": question,
        "context": context
    })
    return decision.strip()


# ==========================================================
# Prompt for Query Rewriting
# Used when the initial retrieval is insufficient
# ==========================================================

query_rewriter_prompt = PromptTemplate(
    template="""
You are an expert query rewriting assistant.

Your task is to rewrite the user's question to improve document retrieval.

Guidelines:
- Preserve the original meaning.
- Make the query more specific and explicit.
- Do not answer the question.
- Do not add information that is not implied by the original question.
- Return only the rewritten query.

Original Question:
{question}

Rewritten Query:
""",
    input_variables=["question"]
)


query_rewriter = (
    query_rewriter_prompt
    | llm
    | StrOutputParser()
)


def rewrite_query(question):

    rewritten_query = query_rewriter.invoke({
        "question": question
    })

    return rewritten_query.strip()


# ==========================================================
# Prompt for Answer Generation
# Generates an answer using only the retrieved context
# ==========================================================

generator_prompt = PromptTemplate(
    template="""
You are a helpful AI assistant.

Answer the user's question using ONLY the provided context.

Instructions:

- Base your answer only on the retrieved context.
- Do not use outside knowledge.
- If the context contains enough information, answer clearly and concisely.
- If the context truly does not contain the answer, reply exactly:

I couldn't find enough information in the provided documents.

Question:
{question}

Context:
{context}

Answer:
""",
    input_variables=["question", "context"]
)

generator = (
    generator_prompt
    | llm
    | StrOutputParser()
)

def generate_answer(question, retrieved_docs):

    context = format_context(retrieved_docs)

    answer = generator.invoke({
        "question": question,
        "context": context
    })

    return answer.strip()

def get_sources(retrieved_docs):

    sources = []

    seen = set()

    for doc in retrieved_docs:

        source = doc.metadata.get("source")
        page = doc.metadata.get("page")

        key = (source, page)

        if key not in seen:

            sources.append({
                "source": source,
                "page": page
            })

            seen.add(key)

    return sources



# ==========================================================
# Corrective RAG Pipeline
#
# Workflow:
# 1. Retrieve relevant documents.
# 2. Evaluate retrieval quality.
# 3. If relevant, generate the answer.
# 4. Otherwise, rewrite the query.
# 5. Retrieve again.
# 6. Re-evaluate the new context.
# 7. Generate the answer if successful.
# 8. Otherwise, return a fallback response.
# ==========================================================

def corrective_rag(question):

    # =========================
    # First Retrieval
    # =========================
    
    retrieved_docs = retriever.invoke(question)


    # =========================
    # Evaluate Retrieved Context
    # =========================

    decision = evaluate_context(
        question,
        retrieved_docs
    )


    # =========================
    # Case 1: Relevant Context
    # =========================

    if decision == "Relevant":

        answer = generate_answer(
            question,
            retrieved_docs
        )

        sources = get_sources(
            retrieved_docs
        )

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "rewritten": False
        }


    # =========================
    # Case 2: Not Relevant
    # =========================

    else:

        # Rewrite Query

        rewritten_query = rewrite_query(
            question
        )


        # Retrieve Again

        new_retrieved_docs = retriever.invoke(
            rewritten_query
        )


        # Evaluate Again

        new_decision = evaluate_context(
            rewritten_query,
            new_retrieved_docs
        )


        # =========================
        # Second Retrieval Successful
        # =========================

        if new_decision == "Relevant":

            answer = generate_answer(
                rewritten_query,
                new_retrieved_docs
            )

            sources = get_sources(
                new_retrieved_docs
            )

            return {
                "question": question,
                "rewritten_query": rewritten_query,
                "answer": answer,
                "sources": sources,
                "rewritten": True
            }


        # =========================
        # Still Not Relevant
        # =========================

        else:

            return {
                "question": question,
                "answer": "I couldn't find enough information in the provided documents.",
                "sources": [],
                "rewritten": True,
                "rewritten_query": rewritten_query
            }
