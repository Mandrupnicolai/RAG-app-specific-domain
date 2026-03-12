import json
import math
import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")


@dataclass
class Chunk:
    source: str
    index: int
    text: str


SUPPORTED_EXTS = {".txt", ".pdf", ".docx"}


def iter_text_files(root_dir: str) -> Iterable[str]:
    for name in os.listdir(root_dir):
        path = os.path.join(root_dir, name)
        _, ext = os.path.splitext(name.lower())
        if os.path.isfile(path) and ext in SUPPORTED_EXTS:
            yield path


def read_text(path: str) -> str:
    _, ext = os.path.splitext(path.lower())
    if ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    return ""


def read_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        print("Skipping PDF (missing dependency pypdf):", os.path.basename(path))
        return ""

    try:
        reader = PdfReader(path)
        text_parts = []
        for page in reader.pages:
            text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts)
    except Exception as exc:
        print(f"Skipping PDF (read error): {os.path.basename(path)} - {exc}")
        return ""


def read_docx(path: str) -> str:
    try:
        from docx import Document
    except ImportError:
        print("Skipping DOCX (missing dependency python-docx):", os.path.basename(path))
        return ""

    try:
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as exc:
        print(f"Skipping DOCX (read error): {os.path.basename(path)} - {exc}")
        return ""


def docx_sections(path: str) -> List[str]:
    try:
        from docx import Document
    except ImportError:
        print("Skipping DOCX (missing dependency python-docx):", os.path.basename(path))
        return []

    try:
        doc = Document(path)
        sections: List[str] = []
        current_title = ""
        current_lines: List[str] = []
        for p in doc.paragraphs:
            style = (p.style.name or "").lower() if p.style else ""
            text = p.text.strip()
            if not text:
                continue
            if style.startswith("heading"):
                if current_lines:
                    title = current_title or "Section"
                    sections.append(title + "\n" + "\n".join(current_lines))
                current_title = text
                current_lines = []
            else:
                current_lines.append(text)

        if current_lines:
            title = current_title or "Section"
            sections.append(title + "\n" + "\n".join(current_lines))
        return sections
    except Exception as exc:
        print(f"Skipping DOCX (read error): {os.path.basename(path)} - {exc}")
        return []


def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    # Chunk by characters to keep things simple and deterministic
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - overlap)
    return [c for c in chunks if c]


def build_chunks(root_dir: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in iter_text_files(root_dir):
        _, ext = os.path.splitext(path.lower())
        if ext == ".docx":
            sections = docx_sections(path)
            if not sections:
                continue
            idx = 0
            for section in sections:
                for chunk in chunk_text(section):
                    chunks.append(Chunk(source=os.path.basename(path), index=idx, text=chunk))
                    idx += 1
            continue

        text = read_text(path)
        if not text.strip():
            continue
        for i, chunk in enumerate(chunk_text(text)):
            chunks.append(Chunk(source=os.path.basename(path), index=i, text=chunk))
    return chunks


def compute_idf(docs: List[List[str]]) -> Dict[str, float]:
    doc_count = len(docs)
    df: Dict[str, int] = {}
    for tokens in docs:
        seen = set(tokens)
        for t in seen:
            df[t] = df.get(t, 0) + 1
    idf: Dict[str, float] = {}
    for term, count in df.items():
        # Smooth IDF
        idf[term] = math.log((doc_count + 1) / (count + 1)) + 1.0
    return idf


def tf_idf(tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
    tf: Dict[str, int] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    vec: Dict[str, float] = {}
    for t, count in tf.items():
        if t in idf:
            vec[t] = (count / len(tokens)) * idf[t]
    return vec


def vec_norm(vec: Dict[str, float]) -> float:
    return math.sqrt(sum(v * v for v in vec.values()))


def cosine_sim(a: Dict[str, float], b: Dict[str, float], a_norm: float, b_norm: float) -> float:
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    # Iterate over smaller dict
    if len(a) > len(b):
        a, b = b, a
    dot = 0.0
    for k, v in a.items():
        if k in b:
            dot += v * b[k]
    return dot / (a_norm * b_norm)


def ensure_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            norm REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
    return conn


def save_index(
    db_path: str,
    meta_path: str,
    chunks: List[Chunk],
    idf: Dict[str, float],
    vectors: List[Dict[str, float]],
    norms: List[float],
) -> None:
    conn = ensure_db(db_path)
    conn.execute("DELETE FROM chunks")
    conn.executemany(
        "INSERT INTO chunks (source, chunk_index, text, vector_json, norm) VALUES (?, ?, ?, ?, ?)",
        [
            (c.source, c.index, c.text, json.dumps(v), n)
            for c, v, n in zip(chunks, vectors, norms)
        ],
    )
    conn.commit()
    conn.close()

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"idf": idf}, f)


def load_index(db_path: str, meta_path: str) -> Tuple[List[Chunk], List[Dict[str, float]], List[float], Dict[str, float]]:
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    idf = meta.get("idf", {})

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT source, chunk_index, text, vector_json, norm FROM chunks").fetchall()
    conn.close()

    chunks = [Chunk(source=r[0], index=r[1], text=r[2]) for r in rows]
    vectors = [json.loads(r[3]) for r in rows]
    norms = [float(r[4]) for r in rows]
    return chunks, vectors, norms, idf


def build_query_vector(query: str, idf: Dict[str, float]) -> Tuple[Dict[str, float], float]:
    tokens = tokenize(query)
    vec = tf_idf(tokens, idf)
    return vec, vec_norm(vec)


def search(
    query: str,
    db_path: str,
    meta_path: str,
    top_k: int = 3,
) -> List[Tuple[float, Chunk]]:
    chunks, vectors, norms, idf = load_index(db_path, meta_path)
    q_vec, q_norm = build_query_vector(query, idf)
    scored: List[Tuple[float, Chunk]] = []
    for chunk, vec, norm in zip(chunks, vectors, norms):
        score = cosine_sim(q_vec, vec, q_norm, norm)
        if score > 0.0:
            scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]
