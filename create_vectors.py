import sys

from dotenv import load_dotenv
from pinecone import Pinecone
import os
from google import genai
import pymupdf
from google.genai import types

load_dotenv()

pinecone_api_key = os.getenv("PINECONE_API_KEY")
if not pinecone_api_key:
    raise ValueError("PINECONE_API_KEY is missing. Set it in your .env file.")

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is missing. Set it in your .env file.")

pinecone_client = Pinecone(api_key=pinecone_api_key)
vector_index = pinecone_client.Index(os.getenv("PINECONE_INDEX", "learn"))
gemini_client = genai.Client(api_key=gemini_api_key)

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    doc = pymupdf.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def embed_text(text):
    """Embed text using the Gemini embedding model."""
    response = gemini_client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768)
    )
    vectors = response.embeddings[0].values
    return vectors

