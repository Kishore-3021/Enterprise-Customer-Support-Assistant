# Enterprise Customer Support Assistant

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG_Framework-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-00A3E0?style=for-the-badge)](https://faiss.ai/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

An intelligent **Retrieval-Augmented Generation (RAG)** system designed to help customer support executives get accurate answers instantly from internal knowledge sources.

> Inspired by real-world enterprise solutions (e.g. Thomson Reuters support systems).

---

## 🎯 What Problem Does This Solve?

Support teams waste a lot of time searching through:

- Product manuals & FAQs  
- Historical support tickets  
- Release notes & known issues  

This system allows support executives to **ask questions in natural language** and receive accurate, grounded answers with proper source citations.

---

## ✨ Features

- **Multi-Source Retrieval** — Knowledge Base + Historical Tickets + Release Notes
- **Hybrid Search** — Combines Semantic (Vector) + Keyword (BM25) search
- **Reciprocal Rank Fusion** — Smart ranking of results from multiple sources
- **Local LLM Support** — Works with Ollama (Qwen2.5, Llama, etc.)
- **Source Citations** — Every answer shows where the information came from
- **Streamlit Chat UI** — Clean and simple conversational interface
- **Easy to Extend** — Just drop new documents and re-index

---

## 🏗️ Architecture

```text
                        ┌─────────────────────┐
                        │     User Query      │
                        └──────────┬──────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │  Query Processing   │
                        └──────────┬──────────┘
                                   │
                 ┌─────────────────┴─────────────────┐
                 │                                   │
                 ▼                                   ▼
      ┌─────────────────────┐             ┌─────────────────────┐
      │   Vector Search     │             │    BM25 Search      │
      │   (FAISS +          │             │    (Keyword)        │
      │    Embeddings)      │             │                     │
      └──────────┬──────────┘             └──────────┬──────────┘
                 │                                   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │ Reciprocal Rank     │
                        │ Fusion (RRF)        │
                        └──────────┬──────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │ Context + Citations │
                        └──────────┬──────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   LLM Generation    │
                        │ (Ollama / OpenAI)   │
                        └──────────┬──────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   Final Answer      │
                        │   + Sources         │
                        └─────────────────────┘
```

---

## 📁 Project Structure

```text
Enterprise-Customer-Support-Assistant/
├── data/
│   ├── knowledge_base/      # FAQs, manuals, guides
│   ├── tickets/             # Historical support tickets
│   └── release_notes/       # Changelogs & known issues
├── src/
│   ├── config.py            # Configuration
│   ├── document_loader.py   # Load & chunk documents
│   ├── indexer.py           # Create vector embeddings
│   ├── retriever.py         # Hybrid retrieval logic
│   ├── generator.py         # Answer generation
│   └── pipeline.py          # Main RAG pipeline
├── ui/
│   └── app.py               # Streamlit chat interface
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Kishore-3021/Enterprise-Customer-Support-Assistant.git
cd Enterprise-Customer-Support-Assistant
```

### 2. Create virtual environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install langchain-ollama
```

### 4. (Optional) Configure LLM

Create a `.env` file:

```env
# For OpenAI (optional)
OPENAI_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
```

> **Recommended:** Use local Ollama (no API key needed).  
> Make sure Ollama is running with a model (e.g. `qwen2.5:7b-instruct-q4_K_M`).

### 5. Build the index

```bash
python -m src.indexer
```

### 6. Run the application

**Chat UI (Recommended):**
```bash
streamlit run ui/app.py --server.fileWatcherType none
```

**Command Line:**
```bash
python -m src.pipeline --query "How do I reset a user password?"
```

---

## 📄 Adding Your Own Documents

1. Place your files in the correct folders:
   - `data/knowledge_base/` → Product docs, FAQs, guides
   - `data/tickets/` → Past support tickets
   - `data/release_notes/` → Release notes & known issues

2. Supported formats: `.txt`, `.md`, `.pdf`

3. Rebuild the index:
   ```bash
   python -m src.indexer
   ```

---

## 🛠️ Tech Stack

| Component          | Technology                          |
|--------------------|-------------------------------------|
| Framework          | LangChain                           |
| Vector Store       | FAISS                               |
| Embeddings         | sentence-transformers (MiniLM)      |
| Keyword Search     | BM25                                |
| Fusion             | Reciprocal Rank Fusion (RRF)        |
| LLM                | Ollama (Local) / OpenAI             |
| UI                 | Streamlit                           |

---

## 📸 Example Usage

**Query:**  
`How do I reset a user password?`

**Answer:**  
> Go to **Admin Console → Users → Select user → Reset Password**.  
> An email with a temporary link will be sent (expires in 24 hours).  
> For SSO users, password reset must be done through the identity provider.

**Sources:**
- Knowledge Base → `product_faq.txt`
- Historical Tickets → `ticket_examples.txt`

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

---

## 📝 License

This project is licensed under the **MIT License**.

---

**Built with ❤️ for better customer support experiences.**
