import fitz  # PyMuPDF
import uuid
import os
import requests
from chromadb import PersistentClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain.text_splitter import RecursiveCharacterTextSplitter
from core.constants import EMBEDDING_MODEL, OLLAMA_MODEL, OLLAMA_API_URL
import pytesseract
from PIL import Image
from pdf2image import convert_from_path
import docx2txt
from pathlib import Path
import mimetypes

# OCR setup (update path if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Chroma setup
chroma_client = PersistentClient(path="./storage/chroma_storage")
embedding_func = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

def extract_text_from_file(file_path: str) -> str:
    """Extract raw text from supported file formats (PDF, image, docx, txt)."""
    file_ext = Path(file_path).suffix.lower()
    mime_type, _ = mimetypes.guess_type(file_path)

    if file_ext == ".pdf":
        doc = fitz.open(file_path)
        text = "".join(page.get_text() for page in doc)
        if text.strip():
            return text
        images = convert_from_path(file_path)
        return "".join(pytesseract.image_to_string(img) for img in images)

    elif file_ext in [".jpg", ".jpeg", ".png"]:
        return pytesseract.image_to_string(Image.open(file_path))

    elif file_ext in [".doc", ".docx"]:
        return docx2txt.process(file_path)

    elif file_ext == ".txt":
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")

    else:
        return ""

def ingest_document(file_path: str) -> dict:
    """Extract, chunk, embed, and store a document into Chroma."""
    collection_name = str(uuid.uuid4())
    filename = os.path.basename(file_path)

    text = extract_text_from_file(file_path)
    if not text.strip():
        raise ValueError(f"No text extracted from {file_path}.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(text)
    if not chunks:
        raise ValueError(f"No chunks created from {file_path}.")

    embeddings = embedding_func(chunks)

    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_func
    )
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"{collection_name}_chunk_{i}" for i in range(len(chunks))],
        metadatas=[{"filename": filename, "chunk_id": i} for i in range(len(chunks))]
    )

    return {
        "message": f"{len(chunks)} chunks stored in collection {collection_name}",
        "collection_id": collection_name,
        "documents": chunks
    }

class PDFAgent:
    def __init__(self):
        print("Using Ollama API URL:", OLLAMA_API_URL)
        print("Using Ollama model:", OLLAMA_MODEL)

    def answer(self, question, context):
        system_prompt = "You are a strict assistant that uses only the provided context to answer the question."
        user_prompt = f"<content> {context} <content> User Question: {question}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        try:
            response = requests.post(
                url=OLLAMA_API_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "stream": False
                }
            )
            if response.ok:
                return response.json()["message"]["content"].strip()
            else:
                return f"[LLM Error: {response.status_code} {response.text}]"
        except Exception as e:
            return f"[LLM Exception: {str(e)}]"
