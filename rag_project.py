"""
RAG pipeline for querying student documents:
1. Search the schema-based Pinecone document index using the question text.
2. Pass the retrieved context and user query to Groq for an answer grounded in the docs.
"""

import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables before importing local modules that may read env vars at import time
load_dotenv()

from create_vectors import vector_index


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Set it in your .env file or environment variables.")
    return Groq(api_key=api_key)


def retrieve_context(query: str, top_k: int = 2) -> str:
    # This index has a document schema with integrated embeddings, so search it
    # through the documents API and let Pinecone embed the query text.
    results = vector_index.documents.search(
        namespace=os.getenv("PINECONE_NAMESPACE", "default"),
        score_by=[{"type": "embed", "field": "chunk_text", "query": query}],
        top_k=top_k,
        include_fields=["chunk_text"],
    )

    matches = getattr(results, "matches", None)
    if matches is None and isinstance(results, dict):
        matches = results.get("matches", [])

    chunks: list[str] = []
    for match in matches or []:
        text = match.get("chunk_text") if isinstance(match, dict) else getattr(match, "chunk_text", None)
        if text and str(text).strip():
            chunks.append(str(text).strip())

    return "\n---\n".join(chunks)


def answer_question(groq_client: Groq, user_query: str, top_k: int = 2) -> str:
    context_text = retrieve_context(user_query, top_k=top_k)
    if not context_text:
        return (
            "I couldn't retrieve any document chunks. Check that documents have been "
            "ingested into the configured Pinecone index and PINECONE_NAMESPACE."
        )

    system_prompt = {
        "role": "system",
        "content": (
            "You are a helpful assistant that answers questions about students strictly based on "
            "the provided document context. If the answer cannot be found in the context, respond "
            "with 'I don't know'."
        ),
    }

    user_prompt = {
        "role": "user",
        "content": (
            f"Context:\n{context_text if context_text else 'No relevant document found.'}\n\n"
            f"Question:\n{user_query}"
        ),
    }

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[system_prompt, user_prompt],
    )

    return response.choices[0].message.content or "I don't know"


def main() -> None:
    groq_client = get_groq_client()
    user_query = input("YOU: ").strip()

    if not user_query:
        print("AI: Please enter a question.")
        return

    reply = answer_question(groq_client, user_query, top_k=2)
    print(f"AI: {reply}")


if __name__ == "__main__":
    main()
