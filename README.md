# PDF RAG with Gemma — Local AI Document Q&A

A privacy-first, fully local Retrieval-Augmented Generation (RAG) application. Upload PDF documents, ingest them into an in-memory vector store, and ask natural-language questions — answered by a locally running Gemma 4 model via llama.cpp. No cloud APIs, no data leaves your machine.

---

## Architecture at a Glance

```
PDFs → PyPDFLoader → Text Splitter → Embeddings (MiniLM) → FAISS (in-memory)
                                                                      │
User question ──────────────────────────────── similarity search ─────┘
                                                      │
                                               top-3 chunks
                                                      │
                                         RetrievalQA prompt
                                                      │
                                      llama.cpp server (Gemma 4)
                                                      │
                                            Answer in Gradio UI
```

See [DESIGN.md](DESIGN.md) for the full architecture diagram, data flow, and technology rationale.

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10+ | |
| llama.cpp | latest | Pre-built binaries available on the llama.cpp GitHub releases page |
| Gemma 4 GGUF | any quant | Download from HuggingFace (e.g. `gemma-4-it-Q4_K_M.gguf`) |
| Git | any | |

---

## Installation

```bash
# 1. Enter the project directory
cd RAG-PDFs-VectorDB-LangChain-Gradio

# 2. Create and activate a virtual environment
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (Command Prompt)
.venv\Scripts\activate.bat

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

> The first run will download the `all-MiniLM-L6-v2` embedding model (~80 MB) from HuggingFace automatically.

---

## Setting Up llama.cpp + Gemma 4

### Step 1 — Get llama.cpp

Option A: Download a pre-built binary from the [llama.cpp releases page](https://github.com/ggerganov/llama.cpp/releases) for your OS.

Option B: Build from source:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build
cmake --build build --config Release
```

### Step 2 — Download the Gemma 4 GGUF model

Download a quantised GGUF file from HuggingFace. For example:
```
bartowski/gemma-4-GGUF   (search HuggingFace for the latest Gemma 4 GGUF)
```

### Step 3 — Start the llama.cpp server

```bash
# Linux / macOS
./llama-server -m /path/to/gemma-4-it-Q4_K_M.gguf --port 8080 --ctx-size 4096

# Windows
llama-server.exe -m C:\models\gemma-4-it-Q4_K_M.gguf --port 8080 --ctx-size 4096
```

### Step 4 — Verify the server is running

```bash
curl http://localhost:8080/v1/models
```

You should see a JSON response listing the loaded model.

---

## Running the App

```bash
python app.py
```

Gradio will print a local URL — open it in your browser:

```
Running on local URL: http://localhost:7860
```

---

## Using the App

1. **Upload PDFs** — click the file picker in the left panel and select one or more `.pdf` files
2. **Ingest** — click the **Ingest PDFs** button; wait for the status message (e.g. `Ingested 2 PDF(s) — 47 chunks indexed`)
3. **Ask questions** — type your question in the chat panel on the right
4. **View sources** — each answer shows the source PDF filename(s) the context was drawn from
5. **Add more PDFs** — upload additional files and click Ingest again to expand the knowledge base mid-session

---

## Configuration

All settings can be overridden with environment variables before starting the app:

| Environment Variable | Default | Description |
|----------------------|---------|-------------|
| `LLAMA_CPP_BASE_URL` | `http://localhost:8080/v1` | llama.cpp OpenAI-compatible server URL |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `500` | Max characters per document chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `3` | Number of chunks retrieved per query |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature for Gemma |

Example (Linux/macOS):
```bash
export LLAMA_CPP_BASE_URL=http://localhost:9090/v1
export TOP_K=5
python app.py
```

Example (Windows PowerShell):
```powershell
$env:LLAMA_CPP_BASE_URL = "http://localhost:9090/v1"
$env:TOP_K = "5"
python app.py
```

---

## Project Structure

```
RAG-PDFs-VectorDB-LangChain-Gradio/
├── app.py               # Gradio UI — layout, ingest handler, chat handler
├── rag_pipeline.py      # RAGPipeline class — PDF loading, chunking, embedding, retrieval
├── requirements.txt     # Python dependencies
├── DESIGN.md            # Full architecture, data flow, and design decisions
└── README.md            # This file
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `gradio` | Web UI framework |
| `langchain` | RAG orchestration (chains, retrievers) |
| `langchain-community` | PyPDFLoader, FAISS vector store integration |
| `langchain-huggingface` | HuggingFace embeddings wrapper |
| `langchain-openai` | ChatOpenAI client pointed at llama.cpp |
| `faiss-cpu` | In-memory vector similarity search |
| `sentence-transformers` | Open-source embedding models |
| `pypdf` | PDF parsing (used by PyPDFLoader) |
| `openai` | OpenAI-compatible client SDK |
