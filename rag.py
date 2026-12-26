"""Small local RAG CLI backed by Ollama and SQLite."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Iterable

from llama_cpp import Llama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / ".rag" / "index.sqlite3"
EMBED_MODEL_PATH = Path(os.getenv("RAG_EMBED_MODEL_PATH", str(ROOT / "models" / "embedding")))
LLM_MODEL_PATH = Path(os.getenv("RAG_LLM_MODEL_PATH", str(ROOT / "models" / "chat.gguf")))
LLM_CONTEXT_SIZE = int(os.getenv("RAG_CONTEXT_SIZE", "4096"))
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 32
_embedding_model: SentenceTransformer | None = None
_llm: Llama | None = None


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            page INTEGER,
            content TEXT NOT NULL,
            embedding TEXT NOT NULL
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks(source)")
    return conn


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def read_documents(path: Path) -> Iterable[tuple[str, int | None, str]]:
    """Yield (source, page, text) for supported files under path."""
    paths = [path] if path.is_file() else sorted(path.rglob("*"))
    supported = {".txt", ".md", ".pdf"}
    for file_path in paths:
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue
        resolved = file_path.resolve()
        try:
            source = str(resolved.relative_to(ROOT.resolve()))
        except ValueError:
            source = str(resolved)
        if file_path.suffix.lower() == ".pdf":
            try:
                reader = PdfReader(str(file_path))
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        yield source, page_number, text
            except Exception as exc:
                print(f"Skipping {file_path}: could not read PDF ({exc})", file=sys.stderr)
        else:
            try:
                yield source, None, file_path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as exc:
                print(f"Skipping {file_path}: could not read text ({exc})", file=sys.stderr)


def embed(texts: list[str]) -> list[list[float]]:
    global _embedding_model
    if _embedding_model is None:
        if not EMBED_MODEL_PATH.is_dir():
            raise RuntimeError(
                f"Local embedding model folder not found: {EMBED_MODEL_PATH}. "
                "Place a Sentence Transformers model there or set RAG_EMBED_MODEL_PATH."
            )
        try:
            _embedding_model = SentenceTransformer(
                str(EMBED_MODEL_PATH), device="cpu", local_files_only=True
            )
        except Exception as exc:
            raise RuntimeError(f"Could not load local embedding model at {EMBED_MODEL_PATH}: {exc}") from exc
    vectors = _embedding_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def get_llm() -> Llama:
    global _llm
    if _llm is None:
        if not LLM_MODEL_PATH.is_file():
            raise RuntimeError(
                f"Local GGUF chat model not found: {LLM_MODEL_PATH}. "
                "Place a GGUF model there or set RAG_LLM_MODEL_PATH."
            )
        try:
            _llm = Llama(model_path=str(LLM_MODEL_PATH), n_ctx=LLM_CONTEXT_SIZE, verbose=False)
        except Exception as exc:
            raise RuntimeError(f"Could not load local GGUF model at {LLM_MODEL_PATH}: {exc}") from exc
    return _llm


def ingest(path: Path, announce: bool = True) -> None:
    if not path.exists():
        raise RuntimeError(f"Path does not exist: {path}")
    grouped: dict[str, list[tuple[int | None, str]]] = {}
    for source, page, text in read_documents(path):
        grouped.setdefault(source, []).extend((page, chunk) for chunk in split_text(text))
    if not grouped:
        raise RuntimeError(f"No readable PDF, TXT, or Markdown files found at {path}.")

    conn = connect()
    total = 0
    try:
        for source, items in grouped.items():
            conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
            for offset in range(0, len(items), EMBED_BATCH_SIZE):
                batch = items[offset : offset + EMBED_BATCH_SIZE]
                vectors = embed([content for _, content in batch])
                conn.executemany(
                    "INSERT INTO chunks(source, page, content, embedding) VALUES (?, ?, ?, ?)",
                    [
                        (source, page, content, json.dumps(vector))
                        for (page, content), vector in zip(batch, vectors)
                    ],
                )
                total += len(batch)
            if announce:
                print(f"Indexed {source} ({len(items)} chunks)")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    if announce:
        print(f"Done: {total} chunks stored in {DB_PATH.relative_to(ROOT)}")


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def retrieve_chunks(question: str, top_k: int = 5) -> list[dict]:
    if not question.strip():
        raise RuntimeError("Question cannot be empty.")
    conn = connect()
    try:
        rows = conn.execute("SELECT source, page, content, embedding FROM chunks").fetchall()
    finally:
        conn.close()
    if not rows:
        raise RuntimeError("The index is empty. Run: python rag.py ingest documents")

    query_vector = embed([question])[0]
    ranked = sorted(
        ((cosine(query_vector, json.loads(vector)), source, page, content)
         for source, page, content, vector in rows),
        key=lambda item: item[0],
        reverse=True,
    )[: max(1, top_k)]
    return [
        {"score": score, "source": source, "page": page, "content": content}
        for score, source, page, content in ranked
    ]


def answer_question(question: str, top_k: int = 5) -> tuple[str, list[dict]]:
    retrieved = retrieve_chunks(question, top_k)
    context_parts = []
    for item in retrieved:
        source = item["source"]
        page = item["page"]
        location = f"{source}, page {page}" if page else source
        context_parts.append(f"[Source: {location} | similarity: {item['score']:.3f}]\n{item['content']}")
    context = "\n\n---\n\n".join(context_parts)
    prompt = (
        "Answer the question using only the context below. If the context does not contain the answer, "
        "say you do not know based on the provided documents. Cite supporting sources using the exact "
        "[Source: ...] labels.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n/no_think"
    )
    result = get_llm().create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=700,
    )
    answer = result["choices"][0]["message"]["content"].strip()
    # Some Qwen chat templates still include a visible reasoning block even
    # when /no_think is requested. Keep only the user-facing answer.
    answer = re.sub(r"<think>.*?(?:</think>|$)", "", answer, flags=re.DOTALL).strip()
    return answer, retrieved


def query(question: str, top_k: int = 5) -> None:
    answer, _ = answer_question(question, top_k)
    print(answer)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local RAG over PDF, TXT, and Markdown files.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest_parser = subparsers.add_parser("ingest", help="index a file or directory")
    ingest_parser.add_argument("path", type=Path, help="file or directory to index")
    query_parser = subparsers.add_parser("query", help="ask a question against the local index")
    query_parser.add_argument("question", help="question to answer")
    query_parser.add_argument("--top-k", type=int, default=5, help="number of chunks to retrieve (default: 5)")
    args = parser.parse_args()
    try:
        if args.command == "ingest":
            ingest(args.path.resolve())
        else:
            query(args.question, args.top_k)
        return 0
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
