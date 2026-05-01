# PDF RAG with Gemma — Local AI Document Q&A

A privacy-first, fully local Retrieval-Augmented Generation (RAG) application. Upload PDF documents, ask natural-language questions, and evaluate answer quality — all powered by a locally running LLM via llama.cpp. No cloud APIs, no data leaves your machine.

---

## Features

- **Fully local** — LLM inference runs on your machine via llama.cpp; no API keys required
- **Multi-PDF ingestion** — upload and index multiple PDFs in a single session; add more mid-session without restarting
- **Source attribution** — every answer cites the PDF file(s) it drew context from
- **RAGAS evaluation** — score answer quality with Faithfulness, Answer Relevancy, Context Precision, and Context Recall metrics
- **Configurable** — chunk size, retrieval depth, model endpoint, and temperature all tunable via environment variables

---

## Architecture at a Glance

```
PDFs → PyPDFLoader → Text Splitter → Embeddings (MiniLM) → FAISS (in-memory)
                                                                      │
User question ──────────────────────────────── similarity search ─────┘
                                                      │
                                               top-k chunks
                                                      │
                                         RetrievalQA prompt
                                                      │
                                      llama.cpp server (Gemma 4)
                                                      │
                                            Answer + Sources in Gradio UI
```

See [DESIGN.md](DESIGN.md) for the full architecture diagram, data flow, and technology rationale.

---

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10+ | |
| llama.cpp | latest | Pre-built binaries on the [llama.cpp releases page](https://github.com/ggerganov/llama.cpp/releases) |
| Gemma 4 GGUF | any quant | Download from HuggingFace (e.g. `gemma-4-it-Q4_K_M.gguf`) |

---

## Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/RAG-PDFs-VectorDB-LangChain-Gradio
cd RAG-PDFs-VectorDB-LangChain-Gradio

# Create and activate a virtual environment
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

> The first run downloads the `all-MiniLM-L6-v2` embedding model (~80 MB) from HuggingFace automatically.

---

## Setting Up llama.cpp + Gemma 4

### Step 1 — Get llama.cpp

**Option A:** Download a pre-built binary from the [llama.cpp releases page](https://github.com/ggerganov/llama.cpp/releases).

**Option B:** Build from source:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build
cmake --build build --config Release
```

### Step 2 — Download the Gemma 4 GGUF model

Search HuggingFace for a quantised GGUF file, for example:
```
bartowski/gemma-4-GGUF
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

Open the URL Gradio prints in your browser:

```
Running on local URL: http://localhost:7860
```

---

## Using the App

### Chat

1. **Upload PDFs** — use the file picker in the left panel to select one or more `.pdf` files
2. **Ingest** — click **Ingest PDFs** and wait for the status message (e.g. `Ingested 2 PDF(s) — 47 chunks indexed`)
3. **Ask questions** — type your question in the **Chat** tab on the right
4. **View sources** — each answer cites the source PDF filename(s) the context was drawn from
5. **Expand the knowledge base** — upload additional PDFs and click Ingest again at any point during the session

### Evaluate (RAGAS)

After ingesting PDFs, switch to the **Evaluate (RAGAS)** tab to score answer quality:

1. Enter a **question** (the same question you would ask in chat)
2. Optionally enter a **ground truth answer** — this enables the *Context Recall* metric
3. Click **Run Evaluation**
4. View the generated answer alongside four RAGAS metrics:

| Metric | What it measures | Requires ground truth? |
|--------|-----------------|----------------------|
| **Faithfulness** | Does the answer contradict the retrieved context? | No |
| **Answer Relevancy** | Is the answer on-topic for the question? | No |
| **Context Precision** | Are the retrieved chunks actually relevant? | No |
| **Context Recall** | Did retrieval capture all information needed to answer? | Yes |

Scores are colour-coded: 🟢 ≥ 0.7 · 🟡 ≥ 0.4 · 🔴 < 0.4

---

## Configuration

Override any setting with an environment variable before starting the app:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLAMA_CPP_BASE_URL` | `http://localhost:8080/v1` | llama.cpp OpenAI-compatible server URL |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `500` | Max characters per document chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `3` | Number of chunks retrieved per query |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature for the LLM |

**Linux / macOS:**
```bash
export LLAMA_CPP_BASE_URL=http://localhost:9090/v1
export TOP_K=5
python app.py
```

**Windows PowerShell:**
```powershell
$env:LLAMA_CPP_BASE_URL = "http://localhost:9090/v1"
$env:TOP_K = "5"
python app.py
```

---

## Project Structure

```
RAG-PDFs-VectorDB-LangChain-Gradio/
├── app.py               # Gradio UI — layout, ingest, chat, and evaluation handlers
├── rag_pipeline.py      # RAGPipeline class — PDF loading, chunking, embedding, retrieval, RAGAS eval
├── requirements.txt     # Python dependencies
├── DESIGN.md            # Full architecture, data flow, and design decisions
├── CLAUDE.md            # Claude Code guidance for AI-assisted development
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
| `ragas` | RAG evaluation metrics (Faithfulness, Relevancy, Precision, Recall) |
| `datasets` | Hugging Face Datasets — required by RAGAS |
| `tf-keras` | Keras backend required by RAGAS |
