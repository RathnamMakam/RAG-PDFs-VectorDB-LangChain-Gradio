import os

from datasets import Dataset
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from openai import OpenAI as OpenAIClient
from ragas import evaluate
from ragas.embeddings.base import embedding_factory as ragas_embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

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

    def evaluate_rag(self, question: str, ground_truth: str = "") -> dict:
        result = self._qa_chain.invoke({"query": question})
        answer = result["result"]
        contexts = [doc.page_content for doc in result["source_documents"]]

        data: dict = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        }
        has_ground_truth = bool(ground_truth and ground_truth.strip())
        if has_ground_truth:
            data["ground_truth"] = [ground_truth]

        dataset = Dataset.from_dict(data)
        openai_client = OpenAIClient(base_url=LLAMA_CPP_BASE_URL, api_key="not-needed")
        ragas_llm = llm_factory("gemma", client=openai_client)
        ragas_emb = ragas_embedding_factory("huggingface", EMBEDDING_MODEL)

        metrics = [
            Faithfulness(llm=ragas_llm),
            AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb),
            ContextPrecision(llm=ragas_llm),
        ]
        if has_ground_truth:
            metrics.append(ContextRecall(llm=ragas_llm))

        scores = evaluate(dataset, metrics=metrics)
        row = scores.to_pandas().iloc[0]

        return {
            "answer": answer,
            "faithfulness": round(float(row.get("faithfulness", float("nan"))), 4),
            "answer_relevancy": round(float(row.get("answer_relevancy", float("nan"))), 4),
            "context_precision": round(float(row.get("context_precision", float("nan"))), 4),
            **({"context_recall": round(float(row.get("context_recall", float("nan"))), 4)} if has_ground_truth else {}),
        }

    def is_ready(self) -> bool:
        return self._vector_store is not None

    def _build_llm(self) -> ChatOpenAI:
        return ChatOpenAI(
            base_url=LLAMA_CPP_BASE_URL,
            api_key="not-needed",
            model="gemma",
            temperature=LLM_TEMPERATURE,
        )
