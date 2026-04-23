# Design Document: PDF RAG Application

## 1. Overview

A Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents, index their content into an in-memory vector store, and ask natural-language questions answered by a locally running Gemma model via llama.cpp.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Gradio UI                            │
│                                                             │
│   ┌─────────────────────┐   ┌─────────────────────────┐    │
│   │   PDF Upload Panel  │   │      Chat Panel         │    │
│   │  (file picker +     │   │  (question input +      │    │
│   │   Ingest button)    │   │   answer display)       │    │
│   └──────────┬──────────┘   └───────────┬─────────────┘    │
└──────────────┼───────────────────────────┼──────────────────┘
               │                           │
               ▼                           ▼
┌──────────────────────────────────────────────────────────────┐
│                      RAG Pipeline                            │
│                                                              │
│  ┌──────────────┐   ┌───────────────┐   ┌────────────────┐  │
│  │ PDF Loader   │──▶│ Text Splitter │──▶│  Embeddings    │  │
│  │ (PyPDF)      │   │ (Recursive    │   │  (sentence-    │  │
│  │              │   │  CharText     │   │  transformers) │  │
│  └──────────────┘   │  Splitter)    │   └───────┬────────┘  │
│                     └───────────────┘           │           │
│                                                 ▼           │
│                                    ┌────────────────────┐   │
│                                    │  FAISS In-Memory   │   │
│                                    │  Vector Store      │   │
│                                    └────────┬───────────┘   │
│                                             │               │
│            ┌────────────────────────────────┘               │
│            │  Similarity Search (top-k chunks)              │
│            ▼                                                 │
│  ┌──────────────────┐                                        │
│  │  RetrievalQA     │                                        │
│  │  Chain           │                                        │
│  └────────┬─────────┘                                        │
└───────────┼──────────────────────────────────────────────────┘
            │
            ▼
┌───────────────────────────┐
│  llama.cpp Server         │
│  (Gemma 4 GGUF model)     │
│  OpenAI-compatible API    │
│  http://localhost:8080/v1 │
└───────────────────────────┘
```

---

## 3. Components

### 3.1 PDF Ingestion (`rag_pipeline.py → RAGPipeline.ingest`)

| Step | Tool | Detail |
|------|------|--------|
| Load PDFs | `PyPDFLoader` (LangChain) | Reads each page as a `Document` with metadata (source, page number) |
| Split into chunks | `RecursiveCharacterTextSplitter` | `chunk_size=500`, `chunk_overlap=50` — balances context density vs. retrieval precision |
| Generate embeddings | `HuggingFaceEmbeddings` | Model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast, runs on CPU) |
| Store vectors | `FAISS` (in-memory) | Rebuilt on each new ingestion session; not persisted to disk |

### 3.2 Retrieval (`rag_pipeline.py → RAGPipeline.query`)

| Step | Tool | Detail |
|------|------|--------|
| Embed query | Same `HuggingFaceEmbeddings` model | Keeps query and document embeddings in the same vector space |
| Similarity search | FAISS `as_retriever` | Returns top `k=3` most relevant chunks by cosine similarity |
| Prompt assembly | `RetrievalQA` chain | Combines retrieved context + user question into a prompt for the LLM |

### 3.3 LLM Interface (`rag_pipeline.py → _build_llm`)

- Uses `langchain-openai`'s `ChatOpenAI` pointed at the llama.cpp OpenAI-compatible endpoint
- `base_url`: `http://localhost:8080/v1` (configurable via `LLAMA_CPP_BASE_URL` env var)
- `api_key`: `"not-needed"` (llama.cpp does not require auth by default)
- `model`: `"gemma"` (the model name is arbitrary when using llama.cpp server)
- `temperature`: `0.2` (low for factual RAG answers)

### 3.4 UI (`app.py`)

Built with `gr.Blocks` for layout control:

- **Left column**: PDF file picker (multi-file, `.pdf` only) + Ingest button + status box
- **Right column**: `gr.ChatInterface` for multi-turn conversation
- Ingestion and chat are decoupled — user can re-ingest new PDFs mid-session without restarting

---

## 4. Data Flow

### Ingestion Flow
```
User uploads PDFs
      │
      ▼
PyPDFLoader reads each PDF page
      │
      ▼
RecursiveCharacterTextSplitter splits pages into overlapping chunks
      │
      ▼
HuggingFaceEmbeddings encodes each chunk → float32 vector (384-dim)
      │
      ▼
FAISS.from_documents() builds in-memory index
      │
      ▼
RetrievalQA chain assembled with FAISS retriever + Gemma LLM
      │
      ▼
Status message shown in UI ("Ingested N PDFs, M chunks")
```

### Query Flow
```
User types question
      │
      ▼
HuggingFaceEmbeddings encodes question → query vector
      │
      ▼
FAISS similarity search → top-3 chunks
      │
      ▼
RetrievalQA builds prompt:
  "Use the context below to answer the question.
   Context: <chunk1> <chunk2> <chunk3>
   Question: <user question>"
      │
      ▼
Prompt sent to llama.cpp server (POST /v1/chat/completions)
      │
      ▼
Gemma generates answer
      │
      ▼
Answer + source filenames shown in chat UI
```

---

## 5. File Structure

```
RAG-PDFs-VectorDB-LangChain-Gradio/
├── app.py               # Gradio UI entry point
├── rag_pipeline.py      # RAGPipeline class (ingest + query)
├── requirements.txt     # Python dependencies
├── DESIGN.md            # This document
└── README.md            # Setup and usage guide
```

---

## 6. Technology Choices

| Requirement | Choice | Rationale |
|-------------|--------|-----------|
| UI | Gradio | Minimal boilerplate for ML demos; built-in file upload and chat components |
| PDF parsing | LangChain PyPDFLoader | Wraps pypdf; preserves page metadata automatically |
| Text splitting | RecursiveCharacterTextSplitter | Tries paragraph → sentence → word boundaries before hard splits |
| Embeddings | all-MiniLM-L6-v2 | 384-dim, ~80 MB, strong benchmark scores, runs fast on CPU |
| Vector store | FAISS (in-memory) | Zero setup, no external service, sufficient for thousands of document chunks |
| LLM | Gemma 4 via llama.cpp | Fully local, no API cost, privacy-preserving; llama.cpp provides OpenAI-compatible server |
| LLM client | langchain-openai (ChatOpenAI) | llama.cpp exposes an OpenAI-compatible API; reuses the same chain interface |
| Orchestration | LangChain | Standardised Document/Retriever/Chain abstractions; easy to swap components |

---

## 7. Configuration

All tuneable parameters are constants at the top of `rag_pipeline.py`:

| Parameter | Default | Effect |
|-----------|---------|--------|
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model used for embeddings |
| `CHUNK_SIZE` | `500` | Max tokens per document chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `3` | Number of chunks retrieved per query |
| `LLAMA_CPP_BASE_URL` | `http://localhost:8080/v1` | llama.cpp server endpoint |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature for Gemma |

These can also be overridden via environment variables of the same name.

---

## 8. Limitations and Future Improvements

| Limitation | Possible Improvement |
|------------|----------------------|
| Vector store is in-memory and lost on restart | Add optional FAISS `save_local` / `load_local` for persistence |
| Single global pipeline instance (not multi-user safe) | Use `gr.State` to maintain per-session pipeline instances |
| No streaming LLM output | Use `ChatOpenAI` with `streaming=True` and Gradio streaming response |
| Only PDF input supported | Add support for `.txt`, `.docx`, `.html` via LangChain loaders |
| Embeddings recomputed per session | Cache embeddings to disk using a persistent vector store |
