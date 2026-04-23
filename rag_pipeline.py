import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "3"))
LLAMA_CPP_BASE_URL = os.getenv("LLAMA_CPP_BASE_URL", "http://localhost:8080/v1")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))


class RAGPipeline:
    def __init__(self):
        self._embeddings = None  # lazy-loaded on first ingest
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        self._vector_store = None
        self._qa_chain = None

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return self._embeddings

    def ingest(self, file_paths: list[str]) -> str:
        docs = []
        for path in file_paths:
            loader = PyPDFLoader(path)
            docs.extend(loader.load())

        chunks = self.splitter.split_documents(docs)
        self._vector_store = FAISS.from_documents(chunks, self.embeddings)
        self._qa_chain = RetrievalQA.from_chain_type(
            llm=self._build_llm(),
            retriever=self._vector_store.as_retriever(search_kwargs={"k": TOP_K}),
            return_source_documents=True,
        )
        return f"Ingested {len(file_paths)} PDF(s) — {len(chunks)} chunks indexed."

    def query(self, question: str) -> tuple[str, list[str]]:
        result = self._qa_chain.invoke({"query": question})
        answer = result["result"]
        sources = sorted({
            os.path.basename(doc.metadata.get("source", "unknown"))
            for doc in result["source_documents"]
        })
        return answer, sources

    def is_ready(self) -> bool:
        return self._vector_store is not None

    def _build_llm(self) -> ChatOpenAI:
        return ChatOpenAI(
            base_url=LLAMA_CPP_BASE_URL,
            api_key="not-needed",
            model="gemma",
            temperature=LLM_TEMPERATURE,
        )
