"""
Answer generation with grounding and citations.
Supports Ollama (local), OpenAI, and extractive fallback.
"""

from typing import List, Dict, Any, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.config import OPENAI_API_KEY, LLM_MODEL


SYSTEM_PROMPT = """You are an expert customer support assistant for an enterprise software platform.
Your job is to help support executives answer customer questions accurately and professionally.

Rules:
1. Base your answer ONLY on the provided context documents.
2. If the context does not contain enough information, say so clearly and suggest next steps.
3. Always cite the sources you used (e.g., Knowledge Base, Historical Tickets, Release Notes).
4. Be concise, professional, and actionable.
5. When relevant, mention known issues or recent changes from release notes.
6. Structure the answer clearly with bullet points or numbered steps when helpful.
"""

USER_PROMPT = """Context documents:
{context}

Customer question / Support query:
{question}

Provide a clear, accurate answer grounded in the context above. Include source citations."""


def format_context(results: List[Dict[str, Any]]) -> str:
    """Format retrieved documents into a context string."""
    parts = []
    for r in results:
        parts.append(
            f"[Source: {r['source_type']} | File: {r['file_name']}]\n{r['content']}\n"
        )
    return "\n---\n".join(parts)


def get_llm():
    """Return an LLM instance. Prefers Ollama (local), then OpenAI, then fallback."""
    
    # 1. Try Ollama (local) first
    try:
        from langchain_ollama import ChatOllama
        print("Using local Ollama model: qwen2.5:7b-instruct-q4_K_M")
        return ChatOllama(
            model="qwen2.5:7b-instruct-q4_K_M",
            temperature=0.1,
        )
    except Exception as e:
        print(f"Ollama not available: {e}")

    # 2. Fallback to OpenAI
    if OPENAI_API_KEY:
        try:
            from langchain_openai import ChatOpenAI
            print(f"Using OpenAI model: {LLM_MODEL}")
            return ChatOpenAI(model=LLM_MODEL, temperature=0.1, api_key=OPENAI_API_KEY)
        except Exception as e:
            print(f"Could not load OpenAI: {e}")

    # 3. Final fallback
    print("⚠️  No LLM available. Using extractive fallback.")
    return None


def generate_answer(
    question: str,
    retrieved: List[Dict[str, Any]],
    llm=None,
) -> Dict[str, Any]:
    """
    Generate a grounded answer from retrieved documents.
    Returns dict with answer, sources, and raw context.
    """
    if llm is None:
        llm = get_llm()

    context = format_context(retrieved)

    if llm is None:
        # Simple extractive fallback
        answer = _extractive_answer(question, retrieved)
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT),
        ])
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({
            "context": context,
            "question": question,
        })

    sources = [
        {
            "rank": r["rank"],
            "source_type": r["source_type"],
            "file_name": r["file_name"],
        }
        for r in retrieved
    ]

    return {
        "answer": answer,
        "sources": sources,
        "num_sources": len(sources),
        "context_preview": context[:500] + "..." if len(context) > 500 else context,
    }


def _extractive_answer(question: str, retrieved: List[Dict[str, Any]]) -> str:
    """Simple fallback when no LLM is available."""
    if not retrieved:
        return "No relevant information found in the knowledge base. Please escalate or check additional sources."

    lines = ["Based on the available knowledge base, here are the most relevant findings:\n"]
    for r in retrieved[:3]:
        lines.append(f"**From {r['source_type']} ({r['file_name']}):**")
        snippet = r["content"].strip()[:400]
        lines.append(f"{snippet}...\n")

    lines.append("\n_(This is an extractive response. No LLM is currently available.)_")
    return "\n".join(lines)