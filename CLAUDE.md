# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A fully local RAG (Retrieval-Augmented Generation) application that lets users upload PDFs, ask questions about them, and evaluate answer quality. All inference runs locally via llama.cpp — no external API calls.

## Running the Application

**Prerequisites:**
1. Python 3.10+
2. llama.cpp server running locally with a GGUF model (e.g., Gemma 4)

**Setup:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Start llama.cpp server** (in a separate terminal):
```powershell
llama-server.exe -m C:\models\gemma-4-it-Q4_K_M.gguf --port 8080 --ctx-size 4096
```

**Run the app:**
```powershell
python app.py
# Opens Gradio UI at http://localhost:7860
```

## Configuration (Environment Variables)

All parameters are optional and have sensible defaults:

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLAMA_CPP_BASE_URL` | `http://localhost:8080/v1` | llama.cpp OpenAI-compatible endpoint |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `3` | Retrieved chunks per query |
| `LLM_TEMPERATURE` | `0.2` | LLM sampling temperature |

Set in PowerShell before running: `$env:TOP_K = "5"`

## Architecture

Two files implement the entire system:

**`rag_pipeline.py`** — `RAGPipeline` class with three methods:
- `ingest(file_paths)` — PyPDFLoader → RecursiveCharacterTextSplitter → HuggingFaceEmbeddings → FAISS in-memory index → RetrievalQA chain
- `query(question)` — FAISS similarity search (top-K chunks) → ChatOpenAI (llama.cpp) → answer + source filenames
- `evaluate_rag(question, ground_truth)` — Runs the query then scores it with RAGAS metrics (Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall)

**`app.py`** — Gradio `gr.Blocks` UI wiring `ingest_fn`, `chat_fn`, and `evaluate_fn` to a single global `RAGPipeline` instance. Two-column layout: PDF upload left, chat + evaluation tabs right.

**Key design facts:**
- FAISS index is in-memory only — lost on restart, not persisted to disk
- Single global `RAGPipeline` instance — not safe for concurrent users
- Embedding model is lazy-loaded on first `ingest()` call
- llama.cpp exposes an OpenAI-compatible `/v1` API; the code uses `langchain-openai`'s `ChatOpenAI` pointed at it

## RAGAS Evaluation

The evaluation tab uses RAGAS 0.4.x, which requires injecting LLM and embeddings at metric construction time (not via `RunConfig`). The metrics use:
- `llm_factory` with a local OpenAI client for the LLM
- `embedding_factory` with the HuggingFace provider for embeddings

See recent commits for the correct instantiation pattern — RAGAS 0.4 has a non-obvious API.

## Dependencies

| Package | Role |
|---------|------|
| `gradio` | Web UI |
| `langchain`, `langchain-community`, `langchain-huggingface`, `langchain-openai` | RAG pipeline |
| `faiss-cpu` | Vector similarity search |
| `sentence-transformers` | Local embedding model engine |
| `pypdf` | PDF parsing |
| `ragas`, `datasets` | RAG evaluation |
| `tf-keras` | Required by RAGAS |
