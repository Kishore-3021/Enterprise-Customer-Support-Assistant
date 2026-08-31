# Enterprise Customer Support RAG System

An intelligent **multi-source RAG** assistant that helps customer support executives quickly retrieve accurate answers from internal knowledge sources (inspired by real-world systems like Thomson Reuters).

## Features

- **Multi-source retrieval**: Knowledge Base + Historical Tickets + Release Notes
- **Hybrid search**: Dense (FAISS vector) + Sparse (BM25) with Reciprocal Rank Fusion
- **Source citations** on every answer
- **Conversational Streamlit UI**
- Fully local embeddings (no API key required for retrieval)
- Optional OpenAI / any LangChain LLM for generative answers

## Project Structure

```
enterprise_support_rag/
├── data/
│   ├── knowledge_base/     # FAQs, troubleshooting guides, manuals
│   ├── tickets/            # Anonymized historical support tickets
│   └── release_notes/      # Product changelogs & known issues
├── src/
│   ├── config.py           # Settings & paths
│   ├── document_loader.py  # Multi-source document loading + chunking
│   ├── indexer.py          # Embedding + FAISS indexing
│   ├── retriever.py        # Hybrid retriever (Vector + BM25 + RRF)
│   ├── generator.py        # Answer generation with citations
│   └── pipeline.py         # End-to-end RAG pipeline + CLI
├── ui/
│   └── app.py              # Streamlit chat interface
├── vector_store/           # Persisted FAISS index
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set OpenAI key for generative answers
```bash
cp .env.example .env
# Edit .env and add OPENAI_API_KEY=sk-...
```

Without an API key the system still works using extractive answers from retrieved chunks.

### 3. Build the index
```bash
python -m src.indexer
```

### 4. Run a query (CLI)
```bash
python -m src.pipeline --query "How do I reset a user password?"
```

Or interactive mode:
```bash
python -m src.pipeline
```

### 5. Launch the Chat UI
```bash
streamlit run ui/app.py
```

## Sample Queries to Try

- How do I reset a user password?
- Dashboard is loading slowly, what should I check?
- SSO login keeps redirecting in a loop
- What are the API rate limits?
- Recent known issues with custom branding
- How was the password reset email delay fixed?

## How It Works

1. **Indexing**: Documents from three sources are loaded, chunked (800 tokens, 150 overlap), embedded with `all-MiniLM-L6-v2`, and stored in FAISS.
2. **Retrieval**: Query is searched via both vector similarity and BM25. Results are fused with Reciprocal Rank Fusion (RRF).
3. **Generation**: Retrieved chunks + metadata are passed to an LLM (or extractive fallback) to produce a grounded answer with citations.

## Extending the System

- Add more documents to any `data/` subfolder and re-run `python -m src.indexer`
- Change embedding model or chunk size in `src/config.py` or `.env`
- Swap FAISS for Qdrant / Chroma / PGVector for production scale
- Add query rewriting, re-ranking, or agentic routing for advanced use cases

## License

MIT – free to use and modify.
