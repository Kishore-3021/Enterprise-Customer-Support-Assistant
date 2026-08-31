"""
End-to-end RAG pipeline for Enterprise Customer Support.
"""

from typing import Dict, Any, Optional
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.indexer import load_vector_store, build_index
from src.document_loader import load_all_sources, split_documents
from src.retriever import HybridRetriever
from src.generator import generate_answer, get_llm
from src.config import VECTOR_DB_DIR, TOP_K


class SupportRAGPipeline:
    """Main pipeline class."""

    def __init__(self, rebuild_index: bool = False):
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self._initialize(rebuild_index)

    def _initialize(self, rebuild_index: bool = False):
        print("Initializing Enterprise Support RAG Pipeline...")

        if rebuild_index or not VECTOR_DB_DIR.exists() or not any(VECTOR_DB_DIR.iterdir()):
            print("Building / rebuilding index...")
            self.vectorstore = build_index()
        else:
            print("Loading existing vector store...")
            self.vectorstore = load_vector_store()

        # Load documents for BM25
        documents = load_all_sources()
        chunks = split_documents(documents) if documents else []

        self.retriever = HybridRetriever(self.vectorstore, documents=chunks)
        self.llm = get_llm()
        print("✅ Pipeline ready!\n")

    def query(self, question: str, top_k: int = TOP_K) -> Dict[str, Any]:
        """Run a full RAG query."""
        print(f"Query: {question}")
        print("-" * 50)

        # Retrieve
        retrieved = self.retriever.retrieve_with_scores(question, k=top_k)
        print(f"Retrieved {len(retrieved)} chunks")

        # Generate
        result = generate_answer(question, retrieved, llm=self.llm)
        result["question"] = question
        return result

    def print_result(self, result: Dict[str, Any]):
        """Pretty-print a result."""
        print("\n" + "=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(result["answer"])
        print("\n" + "-" * 40)
        print("SOURCES USED:")
        for s in result["sources"]:
            print(f"  [{s['rank']}] {s['source_type']} — {s['file_name']}")
        print("=" * 60 + "\n")


def main():
    """CLI demo."""
    import argparse

    parser = argparse.ArgumentParser(description="Enterprise Support RAG")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the index")
    parser.add_argument("--query", type=str, help="Run a single query")
    args = parser.parse_args()

    pipeline = SupportRAGPipeline(rebuild_index=args.rebuild)

    if args.query:
        result = pipeline.query(args.query)
        pipeline.print_result(result)
    else:
        # Interactive mode
        print("Interactive mode. Type 'quit' to exit.\n")
        while True:
            try:
                q = input("Support Query > ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    break
                if not q:
                    continue
                result = pipeline.query(q)
                pipeline.print_result(result)
            except KeyboardInterrupt:
                break
        print("Goodbye!")


if __name__ == "__main__":
    main()
