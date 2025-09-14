# agents/preprocessor_agent.py
from langchain_core.documents import Document
import re

def clean_text(text: str) -> str:
    """
    Basic cleanup:
    - Remove multiple spaces/newlines
    - Remove HTML tags
    """
    text = re.sub(r"\s+", " ", text)         # multiple spaces → single
    text = re.sub(r"\n+", " ", text)         # multiple newlines → single
    text = re.sub(r"<[^>]+>", "", text)      # remove HTML tags
    return text.strip()

def preprocess_documents(docs):
    """
    Normalize docs before storage (clean text + metadata tagging).
    Input: list of strings or list of Document objects
    Output: list of Document objects
    """
    processed = []
    if not isinstance(docs, list):
        return processed

    for i, d in enumerate(docs):
        if isinstance(d, str):
            processed.append(
                Document(page_content=clean_text(d), metadata={"chunk_id": i})
            )
        elif isinstance(d, Document):
            d.page_content = clean_text(d.page_content)
            d.metadata = d.metadata or {}
            d.metadata["chunk_id"] = i
            processed.append(d)

    return processed
