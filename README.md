# RAG App: Legal Contracts (Local First, Optional LLM)

This is a small retrieval-augmented generation (RAG) app tailored to legal contracts. It builds a local TF-IDF index over contract text and answers queries with cited snippets. You can optionally plug in an external LLM endpoint for answer generation.

## Quick Start
1. Put your contract text files in `data/contracts/` (plain `.txt` files).
2. Build the index:
   ```powershell
   python src/ingest.py
   ```
3. Ask a question:
   ```powershell
   python src/ask.py "What is the termination notice period?"
   ```
4. Run the web UI:
   ```powershell
   python src/web.py
   ```
   Then open http://127.0.0.1:8000 in your browser.

## What You Get
- Chunked contract text with simple TF-IDF embeddings
- Cosine similarity search with source citations
- A conservative answer style suitable for legal text (not legal advice)
- Optional external LLM endpoint support
- Optional local LLM backend support (Ollama)
- Simple web UI
- File upload with auto-reindex
- Drag-and-drop upload with progress
- Multi-file upload with batch reindex
- Copy citation button
- Server-side chat history persistence
- Streaming answers (when enabled)
- Click-to-expand citations
- History export (JSON/CSV)
- Session and tag filtering
- DOCX heading-aware chunking

## Files
- `src/ingest.py` builds the index into `storage/index.db` and `storage/index_meta.json`
- `src/ask.py` runs retrieval and prints a short, cited response
- `src/llm.py` answer generation hooks
- `src/web.py` simple web UI
- `src/rag.py` shared utilities
- `data/contracts/` sample data lives here

## Notes
- This is a local, offline baseline. You can optionally point it at an external LLM endpoint.
- For best results, keep contracts in consistent formatting and include section headings.

## Optional: PDF and DOCX ingestion
If you want to ingest PDFs or Word documents, install the optional dependencies:
```powershell
pip install -r requirements.txt
```

## Optional: External LLM endpoint
Set `RAG_LLM_MODE=external` and `RAG_LLM_ENDPOINT` to a URL that accepts JSON:
```json
{
  "query": "...",
  "context": [{"source":"file.txt","chunk_index":0,"text":"..."}]
}
```
The response body is returned as the answer.

## Optional: Local LLM with Ollama
Set `RAG_LLM_MODE=ollama` and optionally:
- `RAG_OLLAMA_URL` (default: http://localhost:11434)
- `RAG_OLLAMA_MODEL` (default: llama3.1)

This will call Ollama's `/api/generate` endpoint using the retrieved context.

## Web UI features
- Server-side chat history persistence
- Highlighted citations
- Upload `.txt`, `.pdf`, or `.docx` and auto-reindex
- Multi-file upload with batch reindex
- Drag-and-drop upload with progress
- Streaming answer toggle
- Click-to-expand citation snippets
- Copy citation button
- History export (JSON/CSV)
- Session and tag filtering

## DOCX heading-aware chunking
If a DOCX document uses Heading styles (Heading 1/2/3), sections are chunked by heading first,
then by size. This improves clause-level retrieval for structured contracts.
