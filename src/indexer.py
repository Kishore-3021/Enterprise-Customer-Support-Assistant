"""
Indexing pipeline: load → chunk → embed → store in FAISS.
"""

import sys
from pathlib import Path

# Allow running as module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from typing import List

from src.config import (
    VECTOR_DB_DIR,
    EMBEDDING_MODEL,
)
from src.document_loader import load_all_sources, split_documents

FAISS_INDEX_PATH = VECTOR_DB_DIR / "faiss_index"


def get_embeddings():
    """Initialize embedding model (local by default)."""
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(chunks: List[Document]) -> FAISS:
    """Create a FAISS vector store and save it to disk."""
    embeddings = get_embeddings()

    print("Creating FAISS vector store...")
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_PATH))
    print(f"Indexed {len(chunks)} chunks and saved to {FAISS_INDEX_PATH}")
    return vectorstore


def load_vector_store() -> FAISS:
    """Load an existing FAISS vector store."""
    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        str(FAISS_INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore


def build_index():
    """Full indexing pipeline."""
    print("=" * 60)
    print("Enterprise Customer Support RAG - Indexing Pipeline")
    print("=" * 60)

    # 1. Load
    documents = load_all_sources()
    if not documents:
        print("No documents found. Please add files to data/ folders.")
        return None

    # 2. Split
    chunks = split_documents(documents)

    # 3. Index
    vectorstore = create_vector_store(chunks)

    print("\n✅ Indexing complete!")
    print(f"Vector store location: {FAISS_INDEX_PATH}")
    return vectorstore


if __name__ == "__main__":
    build_index()
