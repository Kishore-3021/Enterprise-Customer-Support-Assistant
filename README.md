# Enterprise Customer Support RAG System

An intelligent **Retrieval-Augmented Generation (RAG)** assistant designed to help customer support executives quickly find accurate answers from internal company knowledge.

Inspired by real-world systems used by companies like Thomson Reuters.

---

## What is the use of this system?

Customer support teams often waste time searching through:
- Product manuals & FAQs
- Historical support tickets
- Release notes & known issues

This system solves that problem by letting support executives **ask questions in natural language** and instantly get accurate, grounded answers with source citations.

### Who is it for?
- Customer Support Executives / Agents
- Support Team Leads
- Internal Helpdesk teams
- Anyone who needs fast answers from company documents

---

## What will it do?

When a support executive asks a question, the system will:

1. **Search** across multiple knowledge sources at the same time
2. **Retrieve** the most relevant information
3. **Generate** a clear, professional answer
4. **Cite** the exact sources it used

### Example

**Question:**  
> How do I reset a user password?

**Answer:**  
> Go to Admin Console → Users → Select user → Reset Password.  
> An email with a temporary link will be sent (expires in 24 hours).  
> For SSO users, password reset must be done through the identity provider.  
>  
> **Sources:** Knowledge Base (product_faq.txt), Historical Tickets

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Query                           │
│              (Support Executive asks a question)            │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Query Understanding                       │
│              (Optional rewriting / expansion)               │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
        ┌───────────────────┴───────────────────┐
        │                                       │
        ▼                                       ▼
┌───────────────────┐               ┌───────────────────┐
│  Vector Search    │               │   BM25 Search     │
│  (Semantic)       │               │   (Keyword)       │
└─────────┬─────────┘               └─────────┬─────────┘
          │                                   │
          └───────────────────┬───────────────┘
                              │
                              ▼
                ┌─────────────────────────┐
                │   Reciprocal Rank Fusion │
                │   (Hybrid Ranking)       │
                └─────────────┬───────────┘
                              │
                              ▼
                ┌─────────────────────────┐
                │   Context Assembly      │
                │   + Source Citations    │
                └─────────────┬───────────┘
                              │
                              ▼
                ┌─────────────────────────┐
                │   LLM Generation        │
                │   (Local Ollama /       │
                │    OpenAI / Fallback)   │
                └─────────────┬───────────┘
                              │
                              ▼
                ┌─────────────────────────┐
                │   Final Answer          │
                │   + Sources             │
                └─────────────────────────┘
```

### Data Sources Used

| Source              | Purpose                              |
|---------------------|--------------------------------------|
| Knowledge Base      | FAQs, manuals, troubleshooting guides |
| Historical Tickets  | Real past solutions                  |
| Release Notes       | Recent changes & known issues        |

---

## Installation Process

### Prerequisites
- Python 3.10 or higher
- (Optional) Ollama installed with a model (recommended: `qwen2.5:7b-instruct-q4_K_M`)
- (Optional) OpenAI API key

### Step-by-step Setup (Windows)

1. **Open the project folder**
   ```powershell
   cd "C:\Users\krave\OneDrive\Desktop\enterprise_support_rag"
   ```

2. **Create and activate virtual environment**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   pip install langchain-ollama torchvision
   ```

4. **(Optional) Configure LLM**
   
   Create a `.env` file in the project root:
   ```env
   # For local Ollama (recommended)
   # No key needed if using Ollama

   # For OpenAI (optional)
   OPENAI_API_KEY=sk-your-key-here
   LLM_MODEL=gpt-4o-mini
   ```

5. **Build the search index**
   ```powershell
   python -m src.indexer
   ```

6. **Run the application**

   **Option A – Chat UI (Recommended)**
   ```powershell
   streamlit run ui/app.py --server.fileWatcherType none
   ```
   Then open: http://localhost:8501

   **Option B – Command Line**
   ```powershell
   python -m src.pipeline --query "How do I reset a user password?"
   ```

---

## Adding Your Own Documents

1. Place files in the appropriate folders:
   - `data/knowledge_base/` → FAQs, manuals, guides
   - `data/tickets/` → Past support tickets
   - `data/release_notes/` → Changelogs & known issues

2. Supported formats: `.txt`, `.md`, `.pdf`

3. Rebuild the index:
   ```powershell
   python -m src.indexer
   ```

---

## Tech Stack

- **Framework**: LangChain
- **Vector Store**: FAISS
- **Embeddings**: sentence-transformers (`all-MiniLM-L6-v2`)
- **Hybrid Search**: Vector + BM25 + Reciprocal Rank Fusion
- **LLM**: Local Ollama (Qwen2.5) or OpenAI
- **UI**: Streamlit

---

## License

MIT License – free to use and modify.
