# Student Document RAG

This project searches student document text stored in a Pinecone document-schema index, then asks Groq to answer questions using the retrieved passages. Pinecone generates query embeddings through the index's configured embedding model.

## Requirements

- Python 3.10 or later
- A Pinecone account and API key
- A Groq API key
- The packages listed in [`requirements.txt`](requirements.txt)

Create a virtual environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Configure environment

Copy `.env.example` to `.env` and set your API keys. The application reads:

```dotenv
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX=learn
PINECONE_NAMESPACE=default
GROQ_API_KEY=your-groq-api-key
```

`PINECONE_INDEX` defaults to `learn`; `PINECONE_NAMESPACE` defaults to `default`. The index and namespace must match the ones used when your documents were uploaded.

## Create the Pinecone index

Run:

```powershell
python create_vector_index.py
```

The script creates a document-schema index with an integrated `llama-text-embed-v2` embedding on the string field `chunk_text`. If the named index already exists, it leaves it unchanged; verify that its schema contains this field and embedding configuration.

## Add documents

Upload document records to the configured Pinecone index and namespace before asking questions. Each record must include a non-empty `chunk_text` string. The current repository does not include a PDF ingestion script, so creating the index alone does not add document content.

Keep `.env` and API keys private. Documents uploaded to Pinecone are sent to your configured Pinecone account; only upload documents you have permission to use.

## Ask questions

Run:

```powershell
python rag_project.py
```

The script searches the index through Pinecone's Documents API using the query text and the integrated embedding configured on `chunk_text`. It retrieves the top two passages and sends them with the question to Groq using the `openai/gpt-oss-20b` model. If no passages are found, it prints a message asking you to check document ingestion, the index, and `PINECONE_NAMESPACE`.

The Documents API search requires the Pinecone Python SDK version specified by `requirements.txt` (Pinecone 10 or later). The older vector `query()` endpoint does not support document-schema indexes.

## Troubleshooting

- **No document chunks retrieved:** Confirm that records were uploaded, that each has a `chunk_text` field, and that `PINECONE_INDEX` and `PINECONE_NAMESPACE` match the upload settings.
- **The answer is “I don't know”:** The retrieved passages may not contain the answer. Try a more specific question or check the source text that was uploaded.
- **Pinecone says the index uses a document schema:** Use the current `rag_project.py` Documents API search. Do not use `index.query()` for this index type.

## Project files

- `rag_project.py` — retrieves passages and asks Groq to answer.
- `create_vector_index.py` — creates the schema-based Pinecone index.
- `create_vectors.py` — initializes Pinecone and Gemini clients and includes PDF extraction and Gemini embedding helpers.
- `create_vector.py` — an older standalone Groq chat script.
- `docs/` — local PDF files; keep private or sensitive documents out of public repositories.
- `.env.example` — environment variable template.
