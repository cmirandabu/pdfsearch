import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import config


def load_manifest() -> dict:
    if os.path.exists(config.MANIFEST_FILE):
        with open(config.MANIFEST_FILE, "r") as f:
            return json.load(f)
    return {}


def save_manifest(manifest: dict) -> None:
    with open(config.MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2)


def extract_pages(pdf_path: str) -> list[dict]:
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            text = doc[page_num].get_text()
            if text.strip():
                pages.append({"page": page_num + 1, "text": text})
        doc.close()
    except Exception as e:
        print(f"  WARNING: Failed to extract text from {pdf_path}: {e}")
    return pages


def chunk_text(text: str, page_num: int, filename: str) -> list[dict]:
    words = text.split()
    chunks = []
    stride = config.CHUNK_SIZE - config.CHUNK_OVERLAP
    chunk_idx = 0
    for start in range(0, len(words), stride):
        chunk_words = words[start : start + config.CHUNK_SIZE]
        if not chunk_words:
            break
        chunks.append(
            {
                "text": " ".join(chunk_words),
                "source": filename,
                "page": page_num,
                "chunk_index": chunk_idx,
            }
        )
        chunk_idx += 1
        if start + config.CHUNK_SIZE >= len(words):
            break
    return chunks


def make_point_id(filename: str, page: int, chunk_index: int) -> str:
    key = f"{filename}::{page}::{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def ensure_collection(client: QdrantClient) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if config.COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=VectorParams(size=config.VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection: {config.COLLECTION_NAME}")


def delete_vectors_for_file(client: QdrantClient, filename: str) -> None:
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client.delete(
        collection_name=config.COLLECTION_NAME,
        points_selector=Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=filename))]
        ),
    )


def index_folder(folder: str) -> None:
    if not config.QDRANT_URL or not config.QDRANT_API_KEY:
        raise EnvironmentError("QDRANT_URL and QDRANT_API_KEY environment variables must be set.")

    client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    ensure_collection(client)

    model = SentenceTransformer(config.MODEL_NAME)

    manifest = load_manifest()
    pdf_files = sorted(Path(folder).rglob("*.pdf"))

    new_files = [p for p in pdf_files if p.name not in manifest]
    print(f"Found {len(pdf_files)} PDFs total, {len(new_files)} new to index.")

    total_chunks = 0

    for pdf_path in tqdm(new_files, desc="Indexing PDFs"):
        filename = pdf_path.name
        print(f"\nProcessing: {filename}")

        pages = extract_pages(str(pdf_path))
        if not pages:
            print(f"  WARNING: No text extracted from {filename}, skipping.")
            continue

        all_chunks = []
        for page in pages:
            all_chunks.extend(chunk_text(page["text"], page["page"], filename))

        if not all_chunks:
            print(f"  WARNING: No chunks produced for {filename}, skipping.")
            continue

        texts = [c["text"] for c in all_chunks]
        embeddings = model.encode(
            texts,
            batch_size=config.BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        points = [
            PointStruct(
                id=make_point_id(filename, c["page"], c["chunk_index"]),
                vector=embeddings[i].tolist(),
                payload={
                    "source": c["source"],
                    "page": c["page"],
                    "chunk_index": c["chunk_index"],
                    "text": c["text"],
                },
            )
            for i, c in enumerate(all_chunks)
        ]

        client.upsert(collection_name=config.COLLECTION_NAME, points=points)

        manifest[filename] = datetime.now(timezone.utc).isoformat()
        save_manifest(manifest)

        total_chunks += len(all_chunks)
        print(f"  Indexed {len(all_chunks)} chunks (running total: {total_chunks})")

    print(f"\nDone. Total chunks indexed this run: {total_chunks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index PDF files into Qdrant.")
    parser.add_argument("--folder", required=True, help="Path to folder containing PDF files.")
    args = parser.parse_args()
    index_folder(args.folder)
