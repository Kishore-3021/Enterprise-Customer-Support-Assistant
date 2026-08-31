"""
Document loading utilities for multi-source knowledge.
"""

from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    KNOWLEDGE_BASE_DIR,
    TICKETS_DIR,
    RELEASE_NOTES_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def load_documents_from_dir(directory: Path, source_type: str) -> List[Document]:
    """Load all text and PDF files from a directory and attach metadata."""
    documents = []

    if not directory.exists():
        print(f"Warning: Directory {directory} does not exist.")
        return documents

    # Text files
    for ext in ["*.txt", "*.md"]:
        for file_path in directory.glob(ext):
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source_type"] = source_type
                    doc.metadata["file_name"] = file_path.name
                    doc.metadata["source"] = str(file_path)
                documents.extend(docs)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

    # PDFs
    for file_path in directory.glob("*.pdf"):
        try:
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source_type"] = source_type
                doc.metadata["file_name"] = file_path.name
                doc.metadata["source"] = str(file_path)
            documents.extend(docs)
        except Exception as e:
            print(f"Error loading PDF {file_path}: {e}")

    return documents


def load_all_sources() -> List[Document]:
    """Load documents from all configured sources."""
    all_docs = []

    print("Loading Knowledge Base documents...")
    kb_docs = load_documents_from_dir(KNOWLEDGE_BASE_DIR, "knowledge_base")
    all_docs.extend(kb_docs)
    print(f"  → {len(kb_docs)} documents")

    print("Loading Support Tickets...")
    ticket_docs = load_documents_from_dir(TICKETS_DIR, "tickets")
    all_docs.extend(ticket_docs)
    print(f"  → {len(ticket_docs)} documents")

    print("Loading Release Notes...")
    release_docs = load_documents_from_dir(RELEASE_NOTES_DIR, "release_notes")
    all_docs.extend(release_docs)
    print(f"  → {len(release_docs)} documents")

    print(f"\nTotal documents loaded: {len(all_docs)}")
    return all_docs


def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks."""
    splitter = create_text_splitter()
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks
