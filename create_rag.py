"""Extract, chunk, and upload PDF text to a Pinecone integrated-embedding index."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Iterable

import pymupdf
from dotenv import load_dotenv
from pinecone import Pinecone

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = PROJECT_DIR / "docs"
DEFAULT_INDEX = "learn"
DEFAULT_NAMESPACE = "default"
DEFAULT_TEXT_FIELD = "chunk_text"
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150
MAX_DOCUMENTS_PER_REQUEST = 96

logger = logging.getLogger("pdf_ingestion")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text from PDFs and upload chunks to Pinecone."
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--index", default=os.getenv("PINECONE_INDEX", DEFAULT_INDEX))
    parser.add_argument(
        "--namespace", default=os.getenv("PINECONE_NAMESPACE", DEFAULT_NAMESPACE)
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--dry-run", action="store_true", help="Show counts without uploading.")
    return parser.parse_args(argv)


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    """Return normalized text for each page in a PDF."""
    with pymupdf.open(pdf_path) as pdf:
        return [" ".join(page.get_text().split()) for page in pdf]


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into bounded, overlapping chunks, preferring word boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    remaining = text.strip()
    chunks: list[str] = []
    while remaining:
        if len(remaining) <= chunk_size:
            chunks.append(remaining)
            break

        split_at = remaining.rfind(" ", 0, chunk_size + 1)
        if split_at <= 0:
            split_at = chunk_size
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)

        next_start = max(1, split_at - chunk_overlap)
        while next_start < len(remaining) and remaining[next_start].isspace():
            next_start += 1
        remaining = remaining[next_start:]

    return chunks


def make_document_id(pdf_path: Path, chunk_number: int) -> str:
    """Build a stable Pinecone ID from a filename and one-based chunk number."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", pdf_path.stem).strip("_") or "document"
    return f"doc_{slug}_{chunk_number:04d}"


def iter_documents(
    pdf_paths: Iterable[Path], chunk_size: int, chunk_overlap: int
) -> Iterable[dict[str, str]]:
    for pdf_path in pdf_paths:
        pages = extract_pdf_pages(pdf_path)
        page_text = "\n".join(page for page in pages if page)
        chunks = split_text(page_text, chunk_size, chunk_overlap)
        if not chunks:
            logger.warning("Skipping PDF with no extractable text: %s", pdf_path.name)
            continue
        for number, chunk in enumerate(chunks, start=1):
            yield {"_id": make_document_id(pdf_path, number), DEFAULT_TEXT_FIELD: chunk}


def upload_documents(
    documents: list[dict[str, str]], index, namespace: str
) -> int:
    """Upload documents in bounded batches and return the uploaded count."""
    uploaded = 0
    for offset in range(0, len(documents), MAX_DOCUMENTS_PER_REQUEST):
        batch = documents[offset : offset + MAX_DOCUMENTS_PER_REQUEST]
        index.documents.upsert(namespace=namespace, documents=batch)
        uploaded += len(batch)
        logger.info("Uploaded %d of %d chunks", uploaded, len(documents))
    return uploaded


def main(argv: list[str] | None = None) -> int:
    load_dotenv(PROJECT_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

    if args.chunk_size < 1 or args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        logger.error("Chunk overlap must be non-negative and smaller than chunk size.")
        return 2

    docs_dir = args.docs_dir.resolve()
    if not docs_dir.is_dir():
        logger.error("PDF directory does not exist: %s", docs_dir)
        return 2

    pdf_paths = sorted(docs_dir.glob("*.pdf"))
    if not pdf_paths:
        logger.warning("No PDF files found directly inside %s", docs_dir)
        return 0

    try:
        documents = list(iter_documents(pdf_paths, args.chunk_size, args.chunk_overlap))
    except (OSError, pymupdf.FileDataError) as exc:
        logger.error("Could not read PDF: %s", exc)
        return 1

    logger.info("Prepared %d text chunks from %d PDFs", len(documents), len(pdf_paths))
    if args.dry_run:
        logger.info("Dry run complete; no Pinecone requests were made.")
        return 0
    if not documents:
        logger.warning("No non-empty PDF text to upload.")
        return 0

    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        logger.error("PINECONE_API_KEY is missing from the environment or .env file.")
        return 2

    try:
        index = Pinecone(api_key=api_key).index(args.index)
        count = upload_documents(documents, index, args.namespace)
    except Exception:
        logger.exception("Pinecone upload failed.")
        return 1

    logger.info("Successfully uploaded %d chunks to '%s' (%s namespace).", count, args.index, args.namespace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
