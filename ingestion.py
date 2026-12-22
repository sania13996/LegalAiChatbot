import os
import time
import hashlib
import argparse

from pathlib import Path

from dotenv import load_dotenv

from langchain_chroma import Chroma

from langchain_community.document_loaders import PyPDFLoader

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

PDF_FOLDER = BASE_DIR / "LEGAL-DATA"

DB_FOLDER = BASE_DIR / "chroma_db"

COLLECTION_NAME = "legal_documents"

EMBEDDING_MODEL = "models/gemini-embedding-001"

BATCH_SIZE = 3

WAIT_SECONDS = 10


# ==========================================
# 2. DOCUMENT CONFIGURATION
# ==========================================

DOCUMENTS = {

    "BNS": {
        "filename": "BNS 2023.pdf",
        "category": "Criminal Law",
        "act": "Bharatiya Nyaya Sanhita, 2023"
    },

    "BNSS": {
        "filename": "BNSS 2023.pdf",
        "category": "Criminal Procedure",
        "act": "Bharatiya Nagarik Suraksha Sanhita, 2023"
    },

    "BSA": {
        "filename": "BSA.pdf",
        "category": "Evidence Law",
        "act": "Bharatiya Sakshya Adhiniyam, 2023"
    }

}


# ==========================================
# 3. CREATE UNIQUE CHUNK ID
# ==========================================

def create_chunk_id(document):

    source = os.path.basename(
        str(document.metadata.get("source", "unknown"))
    )

    page = str(
        document.metadata.get("page", "unknown")
    )

    content = document.page_content

    unique_text = f"{source}|{page}|{content}"

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


# ==========================================
# 4. LOAD AND SPLIT DOCUMENT
# ==========================================

def prepare_document(document_key):

    config = DOCUMENTS[document_key]

    filename = config["filename"]

    pdf_path = PDF_FOLDER / filename

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    print(f"\nLoading: {filename}")

    loader = PyPDFLoader(
        str(pdf_path)
    )

    pages = loader.load()

    print(
        f"Total PDF pages: {len(pages)}"
    )

    if not pages:

        raise ValueError(
            "No pages were loaded."
        )

    # Add useful legal metadata

    for page in pages:

        page.metadata["category"] = config["category"]

        page.metadata["act"] = config["act"]

        page.metadata["document_name"] = filename

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(
        pages
    )

    print(
        f"Total chunks prepared: {len(chunks)}"
    )

    return chunks


# ==========================================
# 5. CHECK EXISTING DATABASE
# ==========================================

def get_existing_chunk_ids(vector_store):

    records = vector_store.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    existing_ids = set()

    for text, metadata in zip(
        records["documents"],
        records["metadatas"]
    ):

        if not text or not metadata:
            continue

        source = os.path.basename(
            str(metadata.get("source", "unknown"))
        )

        page = str(
            metadata.get("page", "unknown")
        )

        unique_text = f"{source}|{page}|{text}"

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        existing_ids.add(chunk_id)

    return existing_ids


# ==========================================
# 6. INGEST DOCUMENT
# ==========================================

def ingest_document(document_key, apply_changes=False):

    print("\n===================================")

    print(
        f"Processing: {document_key}"
    )

    print("===================================")

    chunks = prepare_document(
        document_key
    )

    if not os.getenv("GOOGLE_API_KEY"):

        print(
            "ERROR: GOOGLE_API_KEY is missing."
        )

        return

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_FOLDER)
    )

    existing_ids = get_existing_chunk_ids(
        vector_store
    )

    print(
        f"Existing unique chunks: {len(existing_ids)}"
    )

    missing_documents = []

    missing_ids = []

    for document in chunks:

        chunk_id = create_chunk_id(
            document
        )

        if chunk_id not in existing_ids:

            missing_documents.append(
                document
            )

            missing_ids.append(
                chunk_id
            )

            existing_ids.add(
                chunk_id
            )

    total_missing = len(
        missing_documents
    )

    print(
        f"New chunks to process: {total_missing}"
    )

    if total_missing == 0:

        print(
            "Document already indexed. Nothing to add."
        )

        return

    # Preview mode prevents accidental writes.

    if not apply_changes:

        print(
            "\nPREVIEW ONLY: No embeddings generated."
        )

        print(
            "No new chunks have been written to ChromaDB."
        )

        return

    # ======================================
    # 7. SAVE IN SMALL BATCHES
    # ======================================

    for start in range(
        0,
        total_missing,
        BATCH_SIZE
    ):

        batch = missing_documents[
            start:start + BATCH_SIZE
        ]

        batch_ids = missing_ids[
            start:start + BATCH_SIZE
        ]

        try:

            vector_store.add_documents(
                documents=batch,
                ids=batch_ids
            )

            processed = min(
                start + BATCH_SIZE,
                total_missing
            )

            print(
                f"Saved {processed}/{total_missing} chunks."
            )

        except Exception as error:

            error_text = str(error)

            if (
                "429" in error_text
                or "RESOURCE_EXHAUSTED" in error_text
            ):

                print(
                    "\nGoogle embedding quota reached."
                )

                print(
                    "Stopping safely. Already saved batches remain."
                )

                return

            print(
                f"\nUnexpected error: {error}"
            )

            print(
                "Stopping. Check the database before retrying."
            )

            return

        time.sleep(
            WAIT_SECONDS
        )

    print(
        f"\n{document_key} indexing completed!"
    )


# ==========================================
# 8. COMMAND-LINE INTERFACE
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Incremental legal document ingestion"
    )

    parser.add_argument(
        "--document",
        choices=DOCUMENTS.keys(),
        required=True
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Generate embeddings and save missing chunks"
    )

    args = parser.parse_args()

    ingest_document(
        document_key=args.document,
        apply_changes=args.apply
    )