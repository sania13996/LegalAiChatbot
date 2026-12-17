import os
import time
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "LEGAL-DATA"
DB_FOLDER = BASE_DIR / "chroma_db"

COLLECTION_NAME = "legal_documents"

BATCH_SIZE = 10
WAIT_SECONDS = 10
MAX_RETRIES = 8


def embed_and_save_documents():

    print("Starting document ingestion...")

    # Initialize embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    # Load PDF documents
    loader = PyPDFDirectoryLoader(str(PDF_FOLDER))
    documents = loader.load()

    print(f"Documents loaded: {len(documents)}")

    if not documents:
        print("No documents found.")
        return

    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    # Initialize ChromaDB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_FOLDER)
    )

    # Check existing records
    existing_count = vector_store._collection.count()

    print(f"Already saved chunks: {existing_count}")

    # Resume from existing count
    remaining_chunks = chunks[existing_count:]

    print(f"Remaining chunks: {len(remaining_chunks)}")

    # Process remaining chunks
    for i in range(0, len(remaining_chunks), BATCH_SIZE):

        batch = remaining_chunks[i:i + BATCH_SIZE]

        for attempt in range(MAX_RETRIES):

            try:
                vector_store.add_documents(batch)

                total_saved = vector_store._collection.count()

                print(
                    f"Successfully saved {total_saved}/{len(chunks)} chunks"
                )

                break

            except Exception as error:

                if "RESOURCE_EXHAUSTED" in str(error) or "429" in str(error):

                    wait_time = min(
                        WAIT_SECONDS * (attempt + 1),
                        120
                    )

                    print(
                        f"Google API rate limit reached. "
                        f"Waiting {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                else:
                    raise

        else:
            print("Maximum retries reached. Stopping safely.")
            return

        time.sleep(WAIT_SECONDS)

    print("All documents successfully saved to ChromaDB!")


if __name__ == "__main__":
    embed_and_save_documents()