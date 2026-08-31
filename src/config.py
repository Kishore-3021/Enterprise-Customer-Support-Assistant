"""
Configuration settings for the Enterprise Customer Support RAG System.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
TICKETS_DIR = DATA_DIR / "tickets"
RELEASE_NOTES_DIR = DATA_DIR / "release_notes"
VECTOR_DB_DIR = BASE_DIR / "vector_store"

# Embedding & LLM
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "5"))
HYBRID_ALPHA = 0.6  # Weight for vector search vs BM25 (0-1)

# Collection names
COLLECTION_KNOWLEDGE = "knowledge_base"
COLLECTION_TICKETS = "support_tickets"
COLLECTION_RELEASES = "release_notes"

# Source metadata
SOURCE_TYPES = {
    "knowledge_base": "Knowledge Base",
    "tickets": "Historical Tickets",
    "release_notes": "Release Notes",
}
