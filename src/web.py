import cgi
import html
import json
import os
import time
import csv
import io
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from ingest import main as ingest_main
from llm import generate_answer, generate_answer_stream
from rag import search

ROOT = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(ROOT, "storage", "index.db")
META_PATH = os.path.join(ROOT, "storage", "index_meta.json")
DATA_DIR = os.path.join(ROOT, "data", "contracts")
HISTORY_PATH = os.path.join(ROOT, "storage", "chat_history.json")


HTML_PAGE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Legal Contracts RAG</title>
  <style>
    :root { color-scheme: light; }
    body { font-family: "Georgia", serif; margin: 32px; background: #f7f3ee; color: #2d2a26; }
    h1 { font-size: 30px; margin-bottom: 8px; }
    .sub { color: #6b645e; margin-bottom: 20px; }
    form { margin-bottom: 18px; }
    textarea { width: 100%; height: 90px; padding: 10px; font-size: 14px; }
    button { padding: 10px 16px; background: #2f4b26; color: #fff; border: none; cursor: pointer; }
    .row { display: flex; gap: 16px; flex-wrap: wrap; }
    .col { flex: 1 1 320px; }
    .card { background: #fff; padding: 16px; border: 1px solid #d9d3cb; margin-top: 12px; }
    .meta { font-size: 12px; color: #6b645e; }
    .answer { white-space: pre-wrap; }
    .history { max-height: 240px; overflow: auto; }
    .chip { display: inline-block; padding: 2px 8px; border: 1px solid #d9d3cb; margin-right: 6px; font-size: 12px; }
    mark { background: #ffe39f; }
    .upload { border: 1px dashed #c6bfb6; padding: 12px; background: #fbf8f4; }
    .drop { border: 2px dashed #b8afa5; padding: 16px; text-align: center; margin-top: 8px; background: #fff; }
    .progress { height: 8px; background: #e8e1d8; margin-top: 8px; }
    .progress > div { height: 100%; width: 0%; background: #2f4b26; transition: width 0.2s; }
    .toggle { background: #efe8dd; color: #2d2a26; border: 1px solid #d9d3cb; padding: 2px 6px; font-size: 12px; }
    .copy { background: #fff; color: #2d2a26; border: 1px solid #d9d3cb; padding: 2px 6px; font-size: 12px; margin-left: 6px; }
    .row-actions { margin-top: 6px; }
  </style>
</head>
<body>
  <h1>Legal Contracts RAG</h1>
  <div class="sub">Local RAG with citations, upload, and optional LLM generation.</div>
  <div class="row">
    <div class="col">
      <form method="post" action="/ask" id="askForm">
        <label for="q">Ask a question</label><br />
        <textarea id="q" name="q" placeholder="e.g., What is the termination notice period?"></textarea><br />
        <label for="tags">Tags (comma-separated)</label><br />
        <input id="tags" name="tags" placeholder="e.g., termination, liability" style="width:100%; padding:6px;" /><br />
        <label><input type="checkbox" id="streamToggle" checked /> Stream answer</label><br />
        <button type="submit">Ask</button>
      </form>
      <div class="card">
        <div class="meta">Answer</div>
        <div id="answer" class="answer">Ask a question to see an answer.</div>
      </div>
      <div class="card">
        <div class="meta">Citations</div>
        <div id="citations"></div>
      </div>
    </div>
    <div class="col">
      <div class="card history">
        <div class="meta">Chat History (server)</div>
        <div class="meta" id="sessionInfo"></div>
        <div class="row-actions">
          <input id="filterTag" placeholder="Filter by tag" style="padding:4px; width: 140px;" />
          <button class="toggle" id="filterBtn" type="button">Filter</button>
          <button class="toggle" id="clearFilterBtn" type="button">Clear</button>
        </div>
        <div class="row-actions">
          <a id="exportJson" href="/history.json" class="toggle">Export JSON</a>
          <a id="exportCsv" href="/history.csv" class="toggle">Export CSV</a>
        </div>
        <div id="history"></div>
      </div>
      <div class="card upload">
        <div class="meta">Upload Documents</div>
        <form method="post" action="/upload" enctype="multipart/form-data" id="uploadForm">
          <input type="file" name="file" accept=".txt,.pdf,.docx" multiple />
          <button type="submit">Upload & Reindex</button>
        </form>
        <div class="drop" id="dropZone">Drag & drop files here</div>
        <div class="progress"><div id="uploadBar"></div></div>
        <div id="uploadStatus" class="meta"></div>
      </div>
      <div class="card">
        <div class="meta">Tips</div>
        <div><span class="chip">txt</span><span class="chip">pdf</span><span class="chip">docx</span></div>
        <div>Keep contracts with headings for better retrieval.</div>
      </div>
    </div>
  </div>
  <script>
    const sessionKey = "legal_rag_session_v1";
    function getSessionId() {
      let id = localStorage.getItem(sessionKey);
      if (!id) {
        id = Math.random().toString(36).slice(2) + Date.now().toString(36);
        localStorage.setItem(sessionKey, id);
      }
      return id;
    }
    async function loadHistory(filterTag = "") {
      const el = document.getElementById("history");
      try {
        const session = getSessionId();
        const qs = new URLSearchParams({ session, tag: filterTag || "" });
        const res = await fetch("/history?" + qs.toString());
        const items = await res.json();
        el.innerHTML = items.map(i => `<div class="card"><div class="meta">${escapeHtml(i.q)}</div><div>${escapeHtml(i.a)}</div></div>`).join("");
        document.getElementById("sessionInfo").textContent = "Session: " + session;
        document.getElementById("exportJson").href = "/history.json?" + qs.toString();
        document.getElementById("exportCsv").href = "/history.csv?" + qs.toString();
      } catch {
        el.innerHTML = "<div class='meta'>History unavailable.</div>";
      }
    }
    function escapeHtml(text) {
      return text.replace(/[&<>"']/g, (c) => (
        { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
      ));
    }
    function highlight(text, query) {
      const tokens = query.toLowerCase().split(/\\s+/).filter(Boolean);
      let out = text;
      tokens.forEach(t => {
        const re = new RegExp(`(${t.replace(/[-/\\\\^$*+?.()|[\\]{}]/g, '\\\\$&')})`, "ig");
        out = out.replace(re, "<mark>$1</mark>");
      });
      return out;
    }
    function renderCitations(citations, q) {
      document.getElementById("citations").innerHTML = citations.map(c => {
        const full = escapeHtml(c.text);
        const short = escapeHtml(c.text.slice(0, 240)) + (c.text.length > 240 ? "..." : "");
        const fullHl = highlight(full, q);
        const shortHl = highlight(short, q);
        return `<div class="card" data-full="${fullHl.replace(/"/g, '&quot;')}" data-short="${shortHl.replace(/"/g, '&quot;')}">` +
          `<div class="meta">Source: ${c.source} (chunk ${c.chunk_index}, score ${c.score.toFixed(3)})</div>` +
          `<div class="snippet">${shortHl}</div>` +
          `<div class="row-actions">` +
          `<button class="toggle" type="button">Expand</button>` +
          `<button class="copy" type="button">Copy citation</button>` +
          `</div>` +
          `</div>`;
      }).join("");
      document.querySelectorAll(".toggle").forEach(btn => {
        btn.addEventListener("click", (e) => {
          const card = e.target.closest(".card");
          const snippet = card.querySelector(".snippet");
          const isExpanded = btn.textContent === "Collapse";
          if (isExpanded) {
            snippet.innerHTML = card.getAttribute("data-short");
            btn.textContent = "Expand";
          } else {
            snippet.innerHTML = card.getAttribute("data-full");
            btn.textContent = "Collapse";
          }
        });
      });
      document.querySelectorAll(".copy").forEach(btn => {
        btn.addEventListener("click", (e) => {
          const card = e.target.closest(".card");
          const snippet = card.querySelector(".snippet");
          const meta = card.querySelector(".meta").textContent;
          const text = `${meta}\n${snippet.textContent}`;
          navigator.clipboard.writeText(text);
          btn.textContent = "Copied";
          setTimeout(() => (btn.textContent = "Copy citation"), 1200);
        });
      });
    }
    async function ask(q, stream) {
      const tags = document.getElementById("tags").value.trim();
      const session = getSessionId();
      if (!stream) {
        const res = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/x-www-form-urlencoded" },
          body: new URLSearchParams({ q, tags, session })
        });
        const data = await res.json();
        document.getElementById("answer").textContent = data.answer || "No answer.";
        renderCitations(data.citations || [], q);
        loadHistory();
        return;
      }

      document.getElementById("answer").textContent = "";
      const es = new EventSource(`/ask_stream?q=${encodeURIComponent(q)}&tags=${encodeURIComponent(tags)}&session=${encodeURIComponent(session)}`);
      let answerText = "";
      es.onmessage = (evt) => {
        const data = JSON.parse(evt.data || "{}");
        if (data.type === "meta") {
          renderCitations(data.citations || [], q);
        }
        if (data.type === "delta") {
          answerText += data.text || "";
          document.getElementById("answer").textContent = answerText;
        }
        if (data.type === "done") {
          es.close();
          loadHistory();
        }
        if (data.type === "error") {
          document.getElementById("answer").textContent = data.message || "Error.";
          es.close();
        }
      };
      es.onerror = () => {
        document.getElementById("answer").textContent = "Streaming error.";
        es.close();
      };
    }
    document.getElementById("askForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = document.getElementById("q").value.trim();
      const stream = document.getElementById("streamToggle").checked;
      if (q) ask(q, stream);
    });
    function uploadFiles(files) {
      const status = document.getElementById("uploadStatus");
      const bar = document.getElementById("uploadBar");
      const xhr = new XMLHttpRequest();
      const formData = new FormData();
      Array.from(files).forEach(f => formData.append("file", f));
      xhr.open("POST", "/upload");
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          const pct = Math.round((e.loaded / e.total) * 100);
          bar.style.width = pct + "%";
          status.textContent = `Uploading... ${pct}%`;
        }
      };
      xhr.onload = () => {
        bar.style.width = "0%";
        try {
          const data = JSON.parse(xhr.responseText || "{}");
          status.textContent = data.message || "Upload complete.";
        } catch {
          status.textContent = "Upload complete.";
        }
      };
      xhr.onerror = () => {
        bar.style.width = "0%";
        status.textContent = "Upload failed.";
      };
      xhr.send(formData);
    }
    document.getElementById("uploadForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const files = e.target.querySelector("input[type=file]").files;
      if (files && files.length) uploadFiles(files);
    });
    const drop = document.getElementById("dropZone");
    drop.addEventListener("dragover", (e) => {
      e.preventDefault();
      drop.style.background = "#f0ebe4";
    });
    drop.addEventListener("dragleave", () => {
      drop.style.background = "#fff";
    });
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.style.background = "#fff";
      const files = e.dataTransfer.files;
      if (files && files.length) uploadFiles(files);
    });
    document.getElementById("filterBtn").addEventListener("click", () => {
      const tag = document.getElementById("filterTag").value.trim();
      loadHistory(tag);
    });
    document.getElementById("clearFilterBtn").addEventListener("click", () => {
      document.getElementById("filterTag").value = "";
      loadHistory("");
    });
    loadHistory();
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: str, content_type: str = "text/html") -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, HTML_PAGE)
            return
        if self.path.startswith("/ask_stream"):
            self._handle_ask_stream()
            return
        if self.path == "/history":
            self._handle_history()
            return
        if self.path.startswith("/history.json"):
            self._handle_history_json()
            return
        if self.path.startswith("/history.csv"):
            self._handle_history_csv()
            return
        self._send(404, "Not found", "text/plain")

    def do_POST(self) -> None:
        if self.path == "/ask":
            self._handle_ask()
            return
        if self.path == "/upload":
            self._handle_upload()
            return
        self._send(404, "Not found", "text/plain")

    def _handle_ask(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8", errors="replace")
        params = parse_qs(body)
        query = (params.get("q") or [""])[0].strip()
        tags = (params.get("tags") or [""])[0].strip()
        session = (params.get("session") or [""])[0].strip()
        if not query:
            self._send(400, json.dumps({"error": "Missing query"}), "application/json")
            return

        results = search(query, DB_PATH, META_PATH, top_k=3)
        chunks = [chunk for _, chunk in results]
        answer = generate_answer(query, chunks)
        citations = [
            {
                "source": c.source,
                "chunk_index": c.index,
                "score": s,
                "text": c.text.replace("\n", " "),
            }
            for s, c in results
        ]
        payload = json.dumps({"answer": answer, "citations": citations})
        self._send(200, payload, "application/json")
        self._save_history(query, answer, session, tags)

    def _handle_ask_stream(self) -> None:
        qs = urlparse(self.path).query
        params = parse_qs(qs)
        query = (params.get("q") or [""])[0].strip()
        tags = (params.get("tags") or [""])[0].strip()
        session = (params.get("session") or [""])[0].strip()
        if not query:
            self._send(400, "Missing query", "text/plain")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            results = search(query, DB_PATH, META_PATH, top_k=3)
            chunks = [chunk for _, chunk in results]
            citations = [
                {
                    "source": c.source,
                    "chunk_index": c.index,
                    "score": s,
                    "text": c.text.replace("\n", " "),
                }
                for s, c in results
            ]
            meta = json.dumps({"type": "meta", "citations": citations})
            self.wfile.write(f"data: {meta}\n\n".encode("utf-8"))
            self.wfile.flush()

            answer_text = ""
            for part in generate_answer_stream(query, chunks):
                answer_text += part
                msg = json.dumps({"type": "delta", "text": part})
                self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                self.wfile.flush()

            done = json.dumps({"type": "done"})
            self.wfile.write(f"data: {done}\n\n".encode("utf-8"))
            self.wfile.flush()
            self._save_history(query, answer_text, session, tags)
        except Exception as exc:
            err = json.dumps({"type": "error", "message": str(exc)})
            self.wfile.write(f"data: {err}\n\n".encode("utf-8"))
            self.wfile.flush()

    def _handle_upload(self) -> None:
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={"REQUEST_METHOD": "POST"},
            )
            fileitems = form["file"] if "file" in form else None
            if not fileitems:
                self._send(400, json.dumps({"message": "No file uploaded"}), "application/json")
                return

            if not isinstance(fileitems, list):
                fileitems = [fileitems]

            saved = []
            for fileitem in fileitems:
                if not fileitem or not fileitem.file or not fileitem.filename:
                    continue
                filename = os.path.basename(fileitem.filename)
                base, ext = os.path.splitext(filename)
                ext = ext.lower()
                if ext not in [".txt", ".pdf", ".docx"]:
                    continue

                safe_base = "".join(ch for ch in base if ch.isalnum() or ch in ("-", "_")).strip() or "contract"
                final_name = f"{safe_base}{ext}"
                dest = os.path.join(DATA_DIR, final_name)
                if os.path.exists(dest):
                    stamp = int(time.time())
                    final_name = f"{safe_base}_{stamp}{ext}"
                    dest = os.path.join(DATA_DIR, final_name)

                with open(dest, "wb") as f:
                    f.write(fileitem.file.read())
                saved.append(final_name)

            if not saved:
                self._send(400, json.dumps({"message": "No supported files uploaded"}), "application/json")
                return

            ingest_main()
            msg = f"Uploaded {len(saved)} file(s) and reindexed."
            self._send(200, json.dumps({"message": msg, "files": saved}), "application/json")
        except Exception as exc:
            self._send(500, json.dumps({"message": f"Upload failed: {exc}"}), "application/json")

    def _handle_history(self) -> None:
        qs = urlparse(self.path).query
        params = parse_qs(qs)
        session = (params.get("session") or [""])[0].strip()
        tag = (params.get("tag") or [""])[0].strip()
        history = self._filter_history(self._load_history(), session, tag)
        payload = json.dumps(history[:20])
        self._send(200, payload, "application/json")

    def _handle_history_json(self) -> None:
        qs = urlparse(self.path).query
        params = parse_qs(qs)
        session = (params.get("session") or [""])[0].strip()
        tag = (params.get("tag") or [""])[0].strip()
        history = self._filter_history(self._load_history(), session, tag)
        self._send(200, json.dumps(history), "application/json")

    def _handle_history_csv(self) -> None:
        qs = urlparse(self.path).query
        params = parse_qs(qs)
        session = (params.get("session") or [""])[0].strip()
        tag = (params.get("tag") or [""])[0].strip()
        history = self._filter_history(self._load_history(), session, tag)

        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["time", "session", "tags", "question", "answer"])
        for item in history:
            writer.writerow([item.get("t", ""), item.get("session", ""), ",".join(item.get("tags", [])), item.get("q", ""), item.get("a", "")])

        data = out.getvalue().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _load_history(self) -> list:
        if not os.path.exists(HISTORY_PATH):
            return []
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except Exception:
        return []
        return []

    def _save_history(self, query: str, answer: str, session: str, tags: str) -> None:
        history = self._load_history()
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        history.insert(
            0,
            {
                "q": query,
                "a": answer,
                "t": int(time.time()),
                "session": session or "unknown",
                "tags": tag_list,
            },
        )
        try:
            with open(HISTORY_PATH, "w", encoding="utf-8") as f:
                json.dump(history[:50], f)
        except Exception:
            pass

    def _filter_history(self, history: list, session: str, tag: str) -> list:
        if session:
            history = [h for h in history if h.get("session") == session]
        if tag:
            history = [h for h in history if tag in h.get("tags", [])]
        return history


def main() -> None:
    host = "127.0.0.1"
    port = int(os.getenv("RAG_PORT", "8000"))
    server = HTTPServer((host, port), Handler)
    print(f"Serving on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
