#!/usr/bin/env python3
"""Démo RAG sur PDF avec extraction structurée de type LangExtract (Google Gemini)."""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any



@dataclass
class Chunk:
    chunk_id: str
    page: int
    text: str


@dataclass
class Extraction:
    chunk_id: str
    page: int
    entities: list[str]
    concepts: list[str]
    summary: str


def read_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_pages(pages: list[tuple[int, str]], chunk_size: int = 900, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, text in pages:
        start = 0
        part = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk_text = text[start:end]
            chunks.append(Chunk(chunk_id=f"p{page}_c{part}", page=page, text=chunk_text))
            if end == len(text):
                break
            start = max(0, end - overlap)
            part += 1
    return chunks


def heuristic_extract(text: str) -> dict[str, Any]:
    entities = sorted(set(re.findall(r"\b[A-Z][A-Za-zÀ-ÿ0-9\-]{2,}\b", text)))[:12]
    concepts = sorted(set(re.findall(r"\b[a-zà-ÿ]{6,}\b", text.lower())))[:12]
    summary = text[:220] + ("..." if len(text) > 220 else "")
    return {"entities": entities, "concepts": concepts, "summary": summary}


def gemini_extract(text: str, model: str = "gemini-1.5-flash") -> dict[str, Any]:
    """Extraction structurée inspirée LangExtract via Gemini JSON output."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return heuristic_extract(text)

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        prompt = (
            "Tu es un extracteur d'information. Retourne un JSON strict avec:\n"
            "entities: liste de noms propres/termes métier,\n"
            "concepts: liste de notions clés,\n"
            "summary: résumé d'une phrase.\n\n"
            f"Texte:\n{text[:6000]}"
        )

        model_obj = genai.GenerativeModel(model)
        response = model_obj.generate_content(
            prompt,
            generation_config={
                "response_mime_type": "application/json",
                "temperature": 0.1,
            },
        )
        data = json.loads(response.text)
        if not isinstance(data, dict):
            return heuristic_extract(text)
        return {
            "entities": data.get("entities", [])[:20],
            "concepts": data.get("concepts", [])[:20],
            "summary": data.get("summary", ""),
        }
    except Exception:
        return heuristic_extract(text)


def build_index(chunks: list[Chunk], output_dir: Path) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer

    output_dir.mkdir(parents=True, exist_ok=True)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c.text for c in chunks])

    extractions: list[Extraction] = []
    for c in chunks:
        extracted = gemini_extract(c.text)
        extractions.append(
            Extraction(
                chunk_id=c.chunk_id,
                page=c.page,
                entities=extracted["entities"],
                concepts=extracted["concepts"],
                summary=extracted["summary"],
            )
        )

    payload = {
        "chunks": [asdict(c) for c in chunks],
        "extractions": [asdict(e) for e in extractions],
        "vocabulary": vectorizer.vocabulary_,
        "idf": vectorizer.idf_.tolist(),
        "matrix": matrix.toarray().tolist(),
    }
    (output_dir / "index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index(index_dir: Path) -> tuple[list[Chunk], list[Extraction], Any, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    data = json.loads((index_dir / "index.json").read_text(encoding="utf-8"))
    chunks = [Chunk(**x) for x in data["chunks"]]
    extractions = [Extraction(**x) for x in data["extractions"]]

    vectorizer = TfidfVectorizer(stop_words="english")
    vectorizer.vocabulary_ = {k: int(v) for k, v in data["vocabulary"].items()}
    import numpy as np

    vectorizer.idf_ = np.array(data["idf"])
    vectorizer._tfidf._idf_diag = None

    matrix = np.array(data["matrix"])
    return chunks, extractions, vectorizer, matrix


def retrieve(query: str, chunks: list[Chunk], vectorizer: Any, matrix: Any, top_k: int = 3) -> list[Chunk]:
    from sklearn.metrics.pairwise import cosine_similarity

    qv = vectorizer.transform([query])
    scores = cosine_similarity(qv, matrix).flatten()
    top_idx = scores.argsort()[::-1][:top_k]
    return [chunks[i] for i in top_idx]


def answer_query(query: str, retrieved: list[Chunk], model: str = "gemini-1.5-flash") -> str:
    context = "\n\n".join([f"[Page {c.page} / {c.chunk_id}] {c.text}" for c in retrieved])
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return (
            "GOOGLE_API_KEY absent. Réponse générée localement:\n"
            f"Question: {query}\n"
            f"Contexte trouvé: {context[:900]}"
        )

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        prompt = (
            "Réponds à la question en t'appuyant uniquement sur le contexte PDF fourni. "
            "Si info absente, dis-le clairement.\n\n"
            f"Question: {query}\n\nContexte:\n{context}"
        )
        model_obj = genai.GenerativeModel(model)
        response = model_obj.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:
        return f"Erreur Gemini ({exc}). Fallback local.\nQuestion: {query}\nContexte: {context[:900]}"


def cmd_index(args: argparse.Namespace) -> None:
    pages = read_pdf(Path(args.pdf))
    chunks = chunk_pages(pages, chunk_size=args.chunk_size, overlap=args.overlap)
    build_index(chunks, Path(args.index_dir))
    print(f"Index créé: {args.index_dir}/index.json ({len(chunks)} chunks)")


def cmd_ask(args: argparse.Namespace) -> None:
    chunks, _, vectorizer, matrix = load_index(Path(args.index_dir))
    retrieved = retrieve(args.query, chunks, vectorizer, matrix, top_k=args.top_k)

    print("=== Chunks récupérés ===")
    for c in retrieved:
        print(f"- {c.chunk_id} (page {c.page})")

    print("\n=== Réponse ===")
    print(answer_query(args.query, retrieved, model=args.model))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Démo LangExtract + RAG PDF")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Indexer un PDF")
    p_index.add_argument("--pdf", required=True, help="Chemin vers le PDF")
    p_index.add_argument("--index-dir", default=".rag_index", help="Dossier de sortie index")
    p_index.add_argument("--chunk-size", type=int, default=900)
    p_index.add_argument("--overlap", type=int, default=120)
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="Interroger l'index")
    p_ask.add_argument("--index-dir", default=".rag_index")
    p_ask.add_argument("--query", required=True)
    p_ask.add_argument("--top-k", type=int, default=3)
    p_ask.add_argument("--model", default="gemini-1.5-flash")
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
