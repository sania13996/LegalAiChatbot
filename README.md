# Indian Legal AI Research Assistant

A Streamlit research assistant for exploring Indian legal documents. It combines retrieval from separate ChromaDB collections with Groq answer generation. The local research option uses ChromaDB's ONNX MiniLM embeddings and does not send embedding requests to Google.

This project is for legal research and education. It is not a substitute for advice from a qualified legal professional. Verify current law, amendments, commencement notifications, and source text before relying on an answer.

## Features

- General Legal Chat, Legal Research, and Hybrid Legal Research modes.
- Separate Gemini-backed and local ONNX-backed legal research databases.
- Local indexing for BNS 2023, BNSS 2023, and BSA.
- PDF upload and analysis with extracted page references.
- Category filtering, chat history, references, and answer downloads.
- Incremental local ingestion with deterministic IDs, preview mode, and batches of ten.

## Architecture

- `app.py` runs the Streamlit interface and uses Groq for answer generation.
- In Legal Research mode, the database selector chooses either the existing Gemini database (`chroma_db` / `legal_documents`) or the local ONNX database (`chroma_db_local` / `legal_documents_local`). These collections use different embedding models and must remain separate.
- `ingestion.py` is the existing Gemini embedding ingestion path. It writes to the Gemini collection and needs `GOOGLE_API_KEY` when applying embeddings.
- `ingestion_local.py` uses ChromaDB's `DefaultEmbeddingFunction` (ONNX MiniLM, 384 dimensions) for local document embeddings. It does not use Google embeddings.
- Groq generates answers for both research paths. Local ONNX embeddings do not make answer generation offline: the question and retrieved excerpts are sent to Groq.
- PDF uploads are analyzed in the current session and are not added to the permanent Chroma collections.

## Requirements

- Python **3.14.4** is the version used to validate this project.
- Internet access is needed to install packages, make Groq requests, and on the first local-model use to download ONNX MiniLM files.
- The local model is cached under `model_cache/`. The cache is generated locally and is excluded from Git. Make sure the project process can write there and that the model host is reachable under your network policy.

## Installation

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation, use the interpreter directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` locally and provide the credentials you need. `GROQ_API_KEY` is required for chatbot answers. `GOOGLE_API_KEY` is required when using the Gemini database path; it is not required for local ONNX retrieval. Never commit `.env` or paste credentials into issue reports.

## Run the chatbot

From the project root, start Streamlit with the active environment:

```sh
python -m streamlit run app.py
```

In **Legal Research**, choose **Gemini database** or **Local ONNX database**. General Legal Chat and Hybrid Legal Research continue to use the existing Gemini-backed retrieval path. The local option supports All Legal Documents, Criminal Law (BNS), Criminal Procedure (BNSS), and Evidence Law (BSA).

## Local document ingestion

Legal PDFs are **not included in this repository**. Obtain the official current Act/rules PDF and applicable amendments from [India Code](https://www.indiacode.gov.in/) or official notifications and Gazette publications from the [eGazette of India](https://egazette.gov.in/). India Code reports that it has moved to the `indiacode.gov.in` domain. Check the Act edition, amendment status, and commencement notifications. Keep the original source URL and retrieval date in your own records.

Place the supported files in a local `LEGAL-DATA/` directory using these exact names:

- `BNS 2023.pdf`
- `BNSS 2023.pdf`
- `BSA.pdf`

`LEGAL-DATA/` is ignored by Git. Confirm that each PDF has selectable text; scanned PDFs may need OCR before indexing. Keep a checksum of downloaded source files if you need to track source revisions.

### Initialize an empty local collection once

`ingestion_local.py` expects `legal_documents_local` to exist. From the project root, run this command once to create or open the persistent `chroma_db_local` database and create or open its `legal_documents_local` collection:

```sh
python -c "from pathlib import Path; import chromadb; from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2; base=Path.cwd(); ONNXMiniLM_L6_V2.DOWNLOAD_PATH=str(base/'model_cache'/'onnx_models'/'all-MiniLM-L6-v2'); client=chromadb.PersistentClient(path=str(base/'chroma_db_local')); client.get_or_create_collection(name='legal_documents_local', embedding_function=DefaultEmbeddingFunction())"
```

This command writes ChromaDB database files locally under `chroma_db_local/`. It does not download legal PDFs and does not automatically index any legal documents. Generated database files are excluded from Git by `.gitignore`.

The first embedding call downloads ChromaDB's ONNX MiniLM model if it is not already cached. Files are stored in `model_cache/onnx_models/all-MiniLM-L6-v2/`. If downloads or writes are blocked, use an approved network and writable cache location; do not bypass device security controls.

Local ONNX embedding and retrieval do not require `GOOGLE_API_KEY`. Retrieval and answer generation are separate operations: `GROQ_API_KEY` is still required for AI-generated chatbot answers, including answers based on locally retrieved passages.

### Preview before applying

Preview is the default and does not write records:

```sh
python ingestion_local.py --document BNS
python ingestion_local.py --document BNSS
python ingestion_local.py --document BSA
```

Review the document, readable chunk count, existing chunk count, and proposed missing chunks. To apply one document after reviewing its preview:

```sh
python ingestion_local.py --document BNS --apply
```

Use the corresponding `BNSS` or `BSA` value for another document. Applying without `--limit` indexes all missing chunks for that selected PDF, in batches of ten. A bounded sample can be applied with `--limit 10`. The script uses deterministic SHA-256 IDs, skips already indexed chunks, preserves existing records, and does not delete records automatically. Back up the local database before substantial indexing.

The local database is independent of `chroma_db`. Never attach Gemini embeddings to `legal_documents_local` or ONNX embeddings to the Gemini collection.

## References and answer quality

Local references display the source PDF filename and stored 1-based PDF page number. They identify retrieved passages and are not independently verified legal citations. Retrieval can miss relevant text or return nearby but unrelated sections; check the source PDF and amendments before relying on an answer. Scanned documents, OCR errors, chunk boundaries, and incomplete corpora can reduce retrieval quality.

## Troubleshooting

- **Missing `GROQ_API_KEY`:** set it in the local `.env`; the key is never needed in source code.
- **Gemini mode reports a missing Google key:** set `GOOGLE_API_KEY` in `.env` or select Local ONNX in Legal Research.
- **ONNX model download fails:** check approved HTTPS access to Chroma's model host and ensure the app can write under `model_cache/`. A local proxy setting can affect Python networking.
- **Collection or dimension errors:** confirm the local path and collection name, and do not mix vectors made by different embedding models.
- **No readable chunks:** verify the PDF filename and that it contains selectable text; scanned PDFs require OCR.
- **Incorrect or weak answer:** inspect the cited PDF pages and compare them with the retrieved passages. Do not treat generated text as an authoritative citation.

## Security and privacy

- Keep `.env`, database files, backups, model caches, and downloaded legal PDFs outside Git. `.env.example` contains empty placeholders only.
- Local ONNX embedding generation is performed on the machine. Groq answer generation sends the question and retrieved context to Groq's service.
- The Gemini database path uses Google's embedding API when querying or indexing that collection.
- Avoid entering confidential client facts unless your organization has approved the service and data handling.

## Known limitations

- Answers depend on the PDFs available locally and their extraction quality; the application does not guarantee that the corpus is complete or current.
- Scanned PDFs do not receive OCR automatically.
- Retrieval results and page references require human verification against official source documents.
- Groq connectivity and service availability are required to generate chatbot answers.
- The pinned requirements describe the tested direct dependencies; transitive dependencies are resolved by pip and are not a complete hash-locked environment.
