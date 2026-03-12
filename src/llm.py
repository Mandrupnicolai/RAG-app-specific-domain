import json
import os
import urllib.request
from typing import Iterable, List

from rag import Chunk


def generate_answer(query: str, chunks: List[Chunk]) -> str:
    mode = os.getenv("RAG_LLM_MODE", "extractive").lower()
    if mode == "ollama":
        return ollama_generate(query, chunks)
    if mode == "external":
        return external_generate(query, chunks)
    return extractive_generate(query, chunks)


def generate_answer_stream(query: str, chunks: List[Chunk]) -> Iterable[str]:
    mode = os.getenv("RAG_LLM_MODE", "extractive").lower()
    if mode == "ollama":
        return ollama_generate_stream(query, chunks)
    if mode == "external":
        return iter([external_generate(query, chunks)])
    return iter([extractive_generate(query, chunks)])


def extractive_generate(query: str, chunks: List[Chunk]) -> str:
    # Conservative, extractive "summary" built from top chunks.
    snippets = []
    for chunk in chunks:
        text = chunk.text.replace("\n", " ").strip()
        snippets.append(text)
    combined = " ".join(snippets)
    if not combined:
        return "I couldn't find a relevant clause in the provided contracts."
    return (
        "Based on the retrieved clauses, the relevant language is:\n"
        f"{combined}\n"
        "Please review the cited sections directly for exact wording."
    )


def external_generate(query: str, chunks: List[Chunk]) -> str:
    endpoint = os.getenv("RAG_LLM_ENDPOINT", "").strip()
    if not endpoint:
        return (
            "LLM endpoint not configured. Set RAG_LLM_ENDPOINT or switch "
            "RAG_LLM_MODE to extractive."
        )

    payload = {
        "query": query,
        "context": [
            {"source": c.source, "chunk_index": c.index, "text": c.text} for c in chunks
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        return body.strip() or "LLM returned an empty response."
    except Exception as exc:
        return f"LLM request failed: {exc}"


def ollama_generate(query: str, chunks: List[Chunk]) -> str:
    base_url = os.getenv("RAG_OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("RAG_OLLAMA_MODEL", "llama3.1")
    system = (
        "You are a cautious legal assistant. Use only the provided context. "
        "If the answer is not in the context, say you cannot find it."
    )
    context_lines = []
    for c in chunks:
        context_lines.append(f"[{c.source} #{c.index}] {c.text}")
    prompt = (
        f"{system}\n\n"
        f"Context:\n{os.linesep.join(context_lines)}\n\n"
        f"Question: {query}\nAnswer:"
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        obj = json.loads(body)
        return (obj.get("response") or "").strip() or "LLM returned an empty response."
    except Exception as exc:
        return f"Ollama request failed: {exc}"


def ollama_generate_stream(query: str, chunks: List[Chunk]) -> Iterable[str]:
    base_url = os.getenv("RAG_OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("RAG_OLLAMA_MODEL", "llama3.1")
    system = (
        "You are a cautious legal assistant. Use only the provided context. "
        "If the answer is not in the context, say you cannot find it."
    )
    context_lines = []
    for c in chunks:
        context_lines.append(f"[{c.source} #{c.index}] {c.text}")
    prompt = (
        f"{system}\n\n"
        f"Context:\n{os.linesep.join(context_lines)}\n\n"
        f"Question: {query}\nAnswer:"
    )
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = obj.get("response")
                if text:
                    yield text
                if obj.get("done"):
                    break
    except Exception as exc:
        yield f"Ollama request failed: {exc}"
