from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import chromadb
from pypdf import PdfReader
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2


BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "LEGAL-DATA"
DB_PATH = BASE_DIR / "chroma_db_local"
MODEL_CACHE = BASE_DIR / "model_cache" / "onnx_models" / "all-MiniLM-L6-v2"
COLLECTION_NAME = "legal_documents_local"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 10

DOCUMENTS = {
    "BNS": {
        "filename": "BNS 2023.pdf",
        "act": "Bharatiya Nyaya Sanhita, 2023",
        "category": "Criminal Law",
    },
    "BNSS": {
        "filename": "BNSS 2023.pdf",
        "act": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "category": "Criminal Procedure",
    },
    "BSA": {
        "filename": "BSA.pdf",
        "act": "Bharatiya Sakshya Adhiniyam, 2023",
        "category": "Evidence Law",
    },
}


# Match the proven test_local_chroma.py ONNX cache configuration.
ONNXMiniLM_L6_V2.DOWNLOAD_PATH = str(MODEL_CACHE)


def split_text(text: str) -> list[str]:
    """Split one PDF page into overlapping character chunks."""
    text = " ".join(text.split())
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def chunk_id(source: str, page: int, text: str) -> str:
    payload = f"{source}|{page}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_chunks(key: str) -> tuple[list[str], list[str], list[dict[str, object]]]:
    config = DOCUMENTS[key]
    path = PDF_DIR / config["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, object]] = []
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError(f"Password-protected PDF is not supported: {path.name}")

    source = path.relative_to(BASE_DIR).as_posix()
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for text in split_text(page_text):
            ids.append(chunk_id(source, page_number, text))
            texts.append(text)
            metadatas.append({
                "document_name": config["filename"],
                "act": config["act"],
                "category": config["category"],
                "page": page_number,
                "source": source,
            })
    if not texts:
        raise ValueError(f"No readable text extracted from {path.name}")
    return ids, texts, metadatas


def get_collection(client: chromadb.PersistentClient):
    try:
        return client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=DefaultEmbeddingFunction(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Expected existing collection {COLLECTION_NAME!r} was not found. "
            "Run the Stage 3 setup first; ingestion will not create it implicitly."
        ) from exc


def verify_collection_state(collection) -> set[str]:
    """Accept only real legal PDF chunks; preserve the cleaned BNS state."""
    if collection.name != COLLECTION_NAME:
        raise RuntimeError(
            f"Safety check failed: expected collection {COLLECTION_NAME!r}, "
            f"found {collection.name!r}. No records were changed."
        )

    records = collection.get(include=["metadatas"])
    ids = set(records["ids"])
    expected_by_source = {
        f"LEGAL-DATA/{config['filename']}": config
        for config in DOCUMENTS.values()
    }
    for item_id, metadata in zip(records["ids"], records["metadatas"]):
        source = metadata.get("source") if isinstance(metadata, dict) else None
        config = expected_by_source.get(source)
        valid_id = (
            len(item_id) == 64
            and all(char in "0123456789abcdef" for char in item_id)
        )
        if config is None or not valid_id:
            raise RuntimeError(
                "Safety check failed: collection contains a non-PDF or "
                f"unexpected record ({item_id!r}). No records were changed."
            )
        if (
            metadata.get("document_name") != config["filename"]
            or metadata.get("act") != config["act"]
            or metadata.get("category") != config["category"]
            or not isinstance(metadata.get("page"), int)
            or metadata["page"] < 1
        ):
            raise RuntimeError(
                "Safety check failed: invalid legal chunk metadata for "
                f"record {item_id!r}. No records were changed."
            )

    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Incrementally index selected legal PDFs locally.")
    parser.add_argument("--document", choices=sorted(DOCUMENTS), required=True)
    parser.add_argument("--apply", action="store_true", help="Write chunks to the local collection.")
    parser.add_argument("--limit", type=int, help="Maximum number of new PDF chunks to apply; useful for a sample run.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    ids, texts, metadatas = prepare_chunks(args.document)
    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = get_collection(client)
    existing = verify_collection_state(collection)
    known = collection.get(include=[])["ids"]
    existing = set(known)
    missing = [(i, t, m) for i, t, m in zip(ids, texts, metadatas) if i not in existing]
    if args.limit is not None:
        missing = missing[:args.limit]

    mode = "APPLY" if args.apply else "PREVIEW"
    print(f"Mode: {mode}")
    print(f"Document: {args.document} ({DOCUMENTS[args.document]['filename']})")
    print(f"Readable chunks extracted: {len(texts)}")
    print(f"Collection count before: {collection.count()}")
    print(f"Matching chunks already present: {len(ids) - sum(1 for i in ids if i not in existing)}")
    print(f"New chunks selected: {len(missing)}")
    print(f"Batch size: {BATCH_SIZE}")
    for index, (item_id, text, metadata) in enumerate(missing[:3], start=1):
        print(f"Preview {index}: id={item_id[:16]}… page={metadata['page']} text={text[:180]!r}")

    if not args.apply:
        print("Preview only: no collection records were changed.")
        return 0

    # The only upsert targets are newly missing PDF chunk IDs. Existing IDs,
    # so existing records are never sent to upsert.
    for offset in range(0, len(missing), BATCH_SIZE):
        batch = missing[offset : offset + BATCH_SIZE]
        collection.add(
            ids=[item[0] for item in batch],
            documents=[item[1] for item in batch],
            metadatas=[item[2] for item in batch],
        )
        print(f"Stored batch {offset // BATCH_SIZE + 1}: {len(batch)} chunks")

    print(f"Collection count after: {collection.count()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
