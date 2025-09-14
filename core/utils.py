# core/utils.py
import uuid
from chromadb import PersistentClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from core.constants import EMBEDDING_MODEL
from retrievers.hybrid_retriever import HybridRetriever
from agents.preprocessor_agent import preprocess_documents
from langchain_core.documents import Document

# Chroma client & embedder
chroma_client = PersistentClient(path="./storage/chroma_storage")
embedding_func = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

UNIVERSAL_COLLECTION = "universal_kb"

def get_or_create_collection(name: str = UNIVERSAL_COLLECTION):
    return chroma_client.get_or_create_collection(
        name=name,
        embedding_function=embedding_func
    )

def store_documents(docs, collection_name: str = UNIVERSAL_COLLECTION):
    collection = get_or_create_collection(collection_name)

    # Convert raw strings → Document objects (if needed)
    if isinstance(docs, list) and docs and isinstance(docs[0], str):
        docs = [Document(page_content=text, metadata={}) for text in docs]

    cleaned_docs = preprocess_documents(docs)

    for doc in cleaned_docs:
        collection.add(
            documents=[doc.page_content],
            metadatas=[doc.metadata],
            ids=[f"{collection_name}_{uuid.uuid4()}"]
        )
    return collection

def retrieve_context(query: str, collection_name: str = UNIVERSAL_COLLECTION, top_k: int = 3):
    """
    Returns (combined_context_string, list_of_documents)
    combined_context_string is short/truncated per chunk so we don't blow LLM memory.
    """
    collection = get_or_create_collection(collection_name)

    # Pull all docs to feed sparse retriever (HybridRetriever expects list of Documents)
    existing = collection.get(include=["documents", "metadatas"])
    docs = []
    if existing and "documents" in existing and existing["documents"]:
        for text, meta in zip(existing["documents"], existing["metadatas"]):
            docs.append(Document(page_content=text, metadata=meta or {}))

    if not docs:
        return "", []

    retriever = HybridRetriever(collection, docs)
    results = retriever.retrieve(query, top_k=top_k)

    if not results:
        return "", []

    # Build a safe combined string: include source metadata & truncate content per chunk (by characters)
    combined_parts = []
    ret_docs = []
    max_chars_per_chunk = 1200  # conservative truncation
    for d in results:
        text = d.page_content or ""
        meta = d.metadata or {}
        source = meta.get("source_url") or meta.get("filename") or "unknown"
        chunk_text = text[:max_chars_per_chunk]
        header = f"[source:{source} chunk_id:{meta.get('chunk_id','?')}] "
        combined_parts.append(header + chunk_text)
        # also store Document-like dict for evaluator (so metadata available)
        ret_docs.append({"page_content": text, "metadata": meta})

    combined_context = "\n\n".join(combined_parts)
    return combined_context, ret_docs
