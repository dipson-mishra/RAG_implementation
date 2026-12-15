"""Create the schema-based Pinecone index used by create_rag.py."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, SchemaBuilder

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_NAME = "learn"
TEXT_FIELD = "chunk_text"


def main() -> int:
    load_dotenv(PROJECT_DIR / ".env")
    index_name = os.getenv("PINECONE_INDEX", DEFAULT_INDEX_NAME)
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("Error: PINECONE_API_KEY is missing from the environment or .env file.", file=sys.stderr)
        return 2

    pinecone = Pinecone(api_key=api_key)
    existing_indexes = {index.name for index in pinecone.list_indexes()}
    if index_name in existing_indexes:
        print(f"Index '{index_name}' already exists; leaving it unchanged.")
        return 0

    schema = (
        SchemaBuilder()
        .add_string_field(TEXT_FIELD, embed={"model": "llama-text-embed-v2"})
        .build()
    )
    pinecone.indexes.create(name=index_name, schema=schema)
    print(f"Created schema-based index '{index_name}' with integrated text embeddings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
