# 📚 Corrective RAG System

An end-to-end **Corrective Retrieval-Augmented Generation (Corrective RAG)** system built with **LangChain**, **Google Gemini**, **HuggingFace Embeddings**, **ChromaDB**, and **Streamlit**.

Unlike a traditional RAG system, this project evaluates the quality of retrieved context before generating an answer. If the retrieved documents are insufficient or irrelevant, the system automatically rewrites the user's query, performs retrieval again, and only generates an answer from verified context, reducing hallucinations and improving reliability.

---

# 🚀 Features

- 📄 Multi-format document ingestion
  - PDF
  - DOCX
  - TXT
  - CSV

- 🧹 Document cleaning and preprocessing

- ✂️ Intelligent document chunking

- 🧠 Sentence embedding generation using HuggingFace

- 🗂️ Chroma Vector Database

- 🔍 Semantic document retrieval

- ✅ Context evaluation using Google Gemini

- 🔄 Automatic query rewriting when retrieval quality is poor

- ♻️ Re-retrieval using the rewritten query

- 🤖 Answer generation using verified context only

- 📑 Source citation

- 🚫 Hallucination reduction

- 💻 Interactive Streamlit interface

---

# 🏗️ Project Architecture

```
User Question
      │
      ▼
Retriever
      │
      ▼
Retrieve Relevant Chunks
      │
      ▼
Context Evaluator
      │
 ┌────┴─────┐
 │          │
Relevant  Not Relevant
 │          │
 ▼          ▼
Generator  Query Rewriter
 │          │
 │          ▼
 │    Retrieve Again
 │          │
 │          ▼
 │   Context Evaluator
 │          │
 └──────┬───┘
        ▼
 Final Answer
        │
        ▼
     Sources
```

---


# ⚙️ Technologies Used

- Python
- LangChain
- Google Gemini
- HuggingFace Embeddings
- ChromaDB
- Streamlit

---

# 📥 Data Processing Pipeline

### 1. Document Loading

The system loads documents from multiple formats:

- PDF
- DOCX
- TXT
- CSV

using LangChain document loaders.

---

### 2. Document Cleaning

The extracted text is cleaned by:

- Removing unnecessary spaces
- Normalizing line breaks
- Preserving document meaning
- Keeping metadata for source attribution

---

### 3. Text Splitting

Documents are split using:

- RecursiveCharacterTextSplitter

Configuration:

- Chunk Size: 1000
- Chunk Overlap: 200

This ensures semantic continuity between chunks.

---

### 4. Embedding Generation

Each chunk is converted into vector embeddings using:

```
sentence-transformers/all-MiniLM-L6-v2
```

---

### 5. Vector Database

Embeddings are stored inside **ChromaDB**, enabling efficient semantic similarity search.

---

# 🔍 Retrieval Pipeline

For every user question:

1. Retrieve Top-K relevant chunks
2. Evaluate retrieved context
3. If relevant:
   - Generate answer
4. Otherwise:
   - Rewrite the query
   - Retrieve again
   - Evaluate again
   - Generate answer if relevant
5. If still irrelevant:
   - Return a safe fallback response

---

# 🧠 Context Evaluation

The system does **not** immediately trust the retrieved documents.

A dedicated **Context Evaluator** powered by **Google Gemini** determines whether the retrieved context is sufficient to answer the user's question.

Possible outputs:

- Relevant
- Not Relevant

---

# 🔄 Query Rewriting

If the retrieved context is weak, the system automatically rewrites the user's question into a clearer and more retrieval-friendly version before searching again.

Example:

Original Question

```
How much do I pay?
```

↓

Rewritten Query

```
What are the tuition payment methods and fees?
```

---

# 🤖 Answer Generation

Answers are generated **only** from the retrieved context.

The language model is explicitly instructed to:

- Use only provided documents
- Avoid external knowledge
- Return a fallback response if information is unavailable

This significantly reduces hallucinations.

---

# 📑 Source Attribution

Every generated answer includes the source documents used during generation, along with page numbers when available.

Example:

```
tuition_policy.pdf (Page 2)

student_handbook.pdf (Page 5)
```

---

# 🖥️ Streamlit Application

The project includes a modern Streamlit interface featuring:

- User-friendly question input
- Example questions
- Query rewriting visualization
- Source display
- Pipeline status
- Clear chat functionality
- Professional UI

---

# 💡 Example Questions

```
How can students pay tuition fees?

Is there an installment plan for tuition payments?

How can I borrow books from the library?

Where can I study?

Does the university provide free laptops?

How can I pay tuition and who should I contact if I have payment issues?
```

---

# 🎯 Key Highlights

- End-to-end Corrective RAG implementation
- Retrieval quality evaluation
- Automatic query rewriting
- Reduced hallucination
- Source-aware responses
- Modern Streamlit deployment
- Modular architecture
- Easy to extend and maintain

---

# 👨‍💻 Author

**Mohamed Alaa Abdella**

AI Engineer | Machine Learning | Deep Learning | NLP | Generative AI

If you found this project useful, feel free to ⭐ the repository.
