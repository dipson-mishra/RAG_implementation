"""Create the schema-based Pinecone index used by the PDF ingestion script."""

import os
import sys

from dotenv import load_dotenv
from pinecone import Pinecone

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INDEX_NAME = "learn"
TEXT_FIELD = "chunk_text"
EMBEDDING_MODEL = "llama-text-embed-v2"


def load_configuration() -> tuple[str, str | None]:
    """Load the index name and API key from the project environment file."""
    load_dotenv(os.path.join(PROJECT_DIR, ".env"))
    index_name = os.getenv("PINECONE_INDEX") or DEFAULT_INDEX_NAME
    api_key = os.getenv("PINECONE_API_KEY")
    return index_name, api_key


def build_index_schema() -> dict:
    """Describe the text field and embedding model without a schema builder."""
    return {
        "fields": {
            TEXT_FIELD: {
                "type": "string",
                "embed": {"model": EMBEDDING_MODEL},
            }
        }
    }


def index_exists(pinecone: Pinecone, index_name: str) -> bool:
    """Return whether Pinecone already has an index with this name."""
    return any(index.name == index_name for index in pinecone.list_indexes())


def main() -> int:
    """Create the configured index if it does not already exist."""
    index_name, api_key = load_configuration()
    if not api_key:
        print(
            "Error: PINECONE_API_KEY is missing from the environment or .env file.",
            file=sys.stderr,
        )
        return 2

    pinecone = Pinecone(api_key=api_key)
    if index_exists(pinecone, index_name):
        print(f"Index '{index_name}' already exists; leaving it unchanged.")
        return 0

    pinecone.indexes.create(name=index_name, schema=build_index_schema())
    print(f"Created schema-based index '{index_name}' with integrated text embeddings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
