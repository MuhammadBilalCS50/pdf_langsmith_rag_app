from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "storage" / "uploads"
CHROMA_DIR = BASE_DIR / "storage" / "chroma_db"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "pdf_rag_collection"


def _require_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")


def setup_langsmith_tracing() -> Dict[str, Any]:
    """Configure LangSmith tracing from environment variables.

    LangChain reads these environment variables automatically. This function only
    normalizes compatible variable names and returns the current tracing status.
    """
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    api_key = os.getenv("LANGSMITH_API_KEY")
    project = os.getenv("LANGSMITH_PROJECT", "pdf-rag-langsmith-demo")

    if tracing_enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = api_key or ""
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")

    return {
        "enabled": tracing_enabled,
        "project": project,
        "has_api_key": bool(api_key),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_embeddings() -> OpenAIEmbeddings:
    _require_openai_key()
    return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def load_pdf(pdf_path: Path) -> List[Document]:
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()
    for doc in documents:
        doc.metadata["source_file"] = pdf_path.name
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def index_pdf(pdf_path: Path) -> Dict[str, Any]:
    setup_langsmith_tracing()
    _require_openai_key()

    document_hash = file_sha256(pdf_path)
    vector_store = get_vector_store()

    existing = vector_store.get(where={"document_hash": document_hash}, limit=1)
    if existing and existing.get("ids"):
        return {
            "status": "already_indexed",
            "file_name": pdf_path.name,
            "document_hash": document_hash,
            "chunks_added": 0,
        }

    raw_documents = load_pdf(pdf_path)
    chunks = chunk_documents(raw_documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["document_hash"] = document_hash
        chunk.metadata["chunk_index"] = index
        chunk.metadata["source_file"] = pdf_path.name

    ids = [f"{document_hash}_{i}" for i in range(len(chunks))]
    vector_store.add_documents(chunks, ids=ids)

    return {
        "status": "indexed",
        "file_name": pdf_path.name,
        "document_hash": document_hash,
        "pages_loaded": len(raw_documents),
        "chunks_added": len(chunks),
    }


def format_docs(docs: List[Document]) -> str:
    formatted = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "unknown")
        source = doc.metadata.get("source_file", doc.metadata.get("source", "unknown"))
        formatted.append(f"[Source {i} | file={source} | page={page}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def answer_query(question: str, top_k: int = 4) -> Dict[str, Any]:
    setup_langsmith_tracing()
    _require_openai_key()

    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(question)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful RAG assistant. Answer only from the provided context. "
                "If the answer is not present, say that the document does not contain enough information. "
                "Cite source numbers in your answer, for example [Source 1].",
            ),
            ("human", "Question:\n{question}\n\nContext:\n{context}"),
        ]
    )

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=0,
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"question": question, "context": format_docs(docs)})

    sources = []
    for i, doc in enumerate(docs, start=1):
        sources.append(
            {
                "source_number": i,
                "file": doc.metadata.get("source_file", doc.metadata.get("source", "unknown")),
                "page": doc.metadata.get("page", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", "unknown"),
                "preview": doc.page_content[:350],
            }
        )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "top_k": top_k,
        "langsmith": setup_langsmith_tracing(),
    }
