# PDF Knowledge Base Ingestion with Pinecone

A focused Python project for preparing PDF content for retrieval. It extracts text, splits it into overlapping chunks, and stores those chunks in a Pinecone document index with integrated embeddings.

The project ingests PDFs into Pinecone, retrieves relevant passages for a question, and uses Groq to draft an answer from those passages.

## How it works

- Reads PDF files directly inside `docs/` using PyMuPDF.
- Normalizes extracted page text and splits it into overlapping character-based chunks.
- Assigns stable IDs based on each source filename and chunk number.
- Sends document records to Pinecone in bounded batches; Pinecone creates embeddings using the index's configured model.
- Provides a dry-run mode to inspect the number of chunks without making Pinecone requests.

## Requirements

- Python 3.10 or later
- A Pinecone account and API key
- The packages in [`requirements.txt`](requirements.txt)

Create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Configure Pinecone

Copy `.env.example` to `.env`, then set `PINECONE_API_KEY`. The optional `PINECONE_INDEX` and `PINECONE_NAMESPACE` settings default to `learn` and `default`.

Create the schema-based document index configured for integrated text embeddings:

```powershell
python create_pinecone_index.py
```

The setup script creates the index only when it does not already exist. It uses the `llama-text-embed-v2` embedding model and the `chunk_text` field. If an index with the same name already exists, confirm that its schema has the same text field and embedding configuration; the script leaves existing indexes unchanged.

## Add and ingest PDFs

The PDFs included in the development workspace are intentionally excluded from the GitHub repository. To use this project, upload or copy your own PDF files into the repository's `docs/` folder first. The folder is kept in Git with a placeholder; PDF files are ignored by Git because they may contain personal or copyrighted information. Add only documents you have permission to publish if you choose to share sample data publicly.

Preview the number of chunks without uploading:

```powershell
python ingest_pdfs_to_pinecone.py --dry-run
```

Upload the chunks:

```powershell
python ingest_pdfs_to_pinecone.py
```

Useful options:

```text
--docs-dir PATH       PDF directory (default: ./docs)
--index NAME          Pinecone index (default: PINECONE_INDEX or learn)
--namespace NAME      Namespace (default: PINECONE_NAMESPACE or default)
--chunk-size N        Maximum chunk length in characters (default: 1200)
--chunk-overlap N     Overlap between chunks in characters (default: 150)
--dry-run             Extract and count chunks without connecting to Pinecone
```

For example, `python ingest_pdfs_to_pinecone.py --chunk-size 900 --chunk-overlap 100`. Scanned PDFs without an embedded text layer may produce no text and are skipped. Re-running ingestion upserts matching chunk IDs. If a source PDF changes and now produces fewer chunks, the old extra chunk IDs are not automatically deleted; remove stale records from Pinecone before relying on the updated document set.

## Project layout

```text
.
├── ingest_pdfs_to_pinecone.py  # PDF extraction, chunking, and document upsert
├── create_pinecone_index.py    # Schema-based Pinecone index setup
├── docs/               # Local PDF inputs (not tracked by Git)
├── .env.example        # Configuration template
└── requirements.txt    # Python dependencies
```

## Ingestion flow

```text
PDFs in docs/
    ↓
Text extraction and whitespace normalization
    ↓
Overlapping chunks with stable document IDs
    ↓
Pinecone Documents API upsert
    ↓
Integrated embedding on the configured index
```

## Key terminology

- **Retrieval-Augmented Generation (RAG):** A pattern that supplies retrieved content to a language model. This project currently prepares documents for the retrieval stage.
- **Chunk:** A bounded section of extracted text. Overlap helps preserve context across adjacent sections.
- **Embedding:** A numeric representation used to find semantically similar text. Pinecone creates it for the configured text field.
- **Document index:** A Pinecone index with a declared schema that stores searchable document fields.
- **Upsert:** Insert a new record or replace a record with the same ID.

## Security and data handling

Keep `.env` and API keys private. Rotate any key that has been exposed. Treat the PDFs placed in `docs/` as data sent to your configured Pinecone account when ingestion runs; check the documents and service settings before uploading sensitive material.

## Next steps

Further work could add stale-chunk cleanup, retries, and automated coverage for extraction and chunking.

## Ask questions about your documents

The `rag_project.py` script retrieves the three most relevant chunks from the configured Pinecone namespace and sends them to Groq for an answer grounded in that context. Set `PINECONE_API_KEY` and `GROQ_API_KEY` in `.env`. You can optionally set `PINECONE_INDEX`, `PINECONE_NAMESPACE`, and `GROQ_MODEL`.

After creating the index and ingesting PDFs, run:

```powershell
python rag_project.py
```
