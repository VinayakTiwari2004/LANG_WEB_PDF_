from typing import List, Union
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer
import logging
import re

try:
    from transformers import pipeline
    _nli_pipeline = pipeline("text-classification", model="cross-encoder/nli-roberta-base")
    _tokenizer = AutoTokenizer.from_pretrained("cross-encoder/nli-roberta-base", use_fast=True)
    NLI_AVAILABLE = True
except Exception as e:
    logging.warning(f"NLI pipeline unavailable: {e}")
    _nli_pipeline = None
    _tokenizer = None
    NLI_AVAILABLE = False

EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

def clean_context(text: str) -> str:
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'\b(Read more|Advertisement|Click here)\b', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_question(query: str) -> str:
    query = query.strip().lower()
    expansions = {
        "ai": "artificial intelligence",
        "ml": "machine learning",
        "covid": "coronavirus pandemic"
    }
    for key, value in expansions.items():
        query = re.sub(r'\b' + key + r'\b', value, query)
    query = re.sub(r'[^\w\s]', '', query)
    return query

def chunk_by_sentence(text: str, max_tokens: int = 380, overlap_tokens: int = 50) -> List[str]:
    import nltk
    nltk.download('punkt', quiet=True)
    from nltk.tokenize import sent_tokenize
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_len = 0
    for sent in sentences:
        tokens = sent.split()
        sent_len = len(tokens)
        if current_len + sent_len <= max_tokens:
            current_chunk.append(sent)
            current_len += sent_len
        else:
            chunks.append(" ".join(current_chunk))
            overlap_sentences = []
            total_overlap = 0
            for s in reversed(current_chunk):
                s_len = len(s.split())
                if total_overlap + s_len <= overlap_tokens:
                    overlap_sentences.insert(0, s)
                    total_overlap += s_len
                else:
                    break
            current_chunk = overlap_sentences + [sent]
            current_len = sum(len(s.split()) for s in current_chunk)
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks

def _chunk_text_by_tokens(text: str, max_tokens: int = 380):
    if _tokenizer:
        ids = _tokenizer.encode(text, add_special_tokens=False)
        for i in range(0, len(ids), max_tokens):
            chunk_ids = ids[i:i + max_tokens]
            yield _tokenizer.decode(chunk_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    else:
        words = text.split()
        for i in range(0, len(words), max_tokens):
            yield " ".join(words[i:i + max_tokens])

def check_nli(sentence: str, context_chunks: List[str]) -> float:
    if not NLI_AVAILABLE or not _nli_pipeline:
        return 0.0
    try:
        max_score = 0.0
        for chunk in context_chunks:
            inp = f"{chunk} </s> {sentence}"
            res = _nli_pipeline(inp)
            if isinstance(res, list) and len(res) > 0:
                label = res[0].get("label", "").lower()
                score = float(res[0].get("score", 0.0))
                if "entail" in label:
                    max_score = max(max_score, score)
        return max_score
    except Exception:
        return 0.0

def check_embedding(sentence: str, context_chunks: List[str]) -> float:
    try:
        emb_sent = EMBEDDER.encode(sentence, convert_to_tensor=True)
        max_sim = 0.0
        for chunk in context_chunks:
            emb_chunk = EMBEDDER.encode(chunk, convert_to_tensor=True)
            sim = util.cos_sim(emb_sent, emb_chunk).item()
            max_sim = max(max_sim, sim)
        return max_sim
    except Exception:
        return 0.0

def is_supported(sentence: str, context_chunks: List[str], nli_threshold: float = 0.6, emb_threshold: float = 0.62,
                 weight_nli: float = 0.7, weight_emb: float = 0.3) -> bool:
    nli_score = check_nli(sentence, context_chunks)
    emb_score = check_embedding(sentence, context_chunks)
    combined_score = weight_nli * nli_score + weight_emb * emb_score
    threshold = weight_nli * nli_threshold + weight_emb * emb_threshold
    return combined_score >= threshold

def _is_sentence_supported_by_context(sentence: str, context_chunks: List[str], nli_threshold: float = 0.6,
                                     emb_threshold: float = 0.62, weight_nli: float = 0.7, weight_emb: float = 0.3):
    return is_supported(sentence, context_chunks, nli_threshold, emb_threshold, weight_nli, weight_emb)

def evaluate_answer(answer: str, contexts: List[Union[str, dict]], nli_threshold: float = 0.6, emb_threshold: float = 0.62,
                    weight_nli: float = 0.7, weight_emb: float = 0.3):
    if not contexts:
        return "[No context available for verification]"
    raw_chunks = []
    for c in contexts:
        if isinstance(c, dict) and "page_content" in c:
            raw_chunks.append(clean_context(c["page_content"]))
        elif isinstance(c, str):
            raw_chunks.append(clean_context(c))
        else:
            try:
                raw_chunks.append(clean_context(str(c)))
            except:
                continue
    combined_text = " ".join(raw_chunks)
    chunked = chunk_by_sentence(combined_text, max_tokens=380, overlap_tokens=50)
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    verified = []
    for s in sentences:
        try:
            supported = is_supported(s, chunked, nli_threshold, emb_threshold, weight_nli, weight_emb)
            if supported:
                verified.append(s)
            else:
                verified.append(f"⚠️ [Unsupported] {s}")
        except Exception as e:
            verified.append(f"[Check error: {e}] {s}")
    return " ".join(verified)

def auto_eval(answer: str, query: str, contexts: List[Union[str, dict]], nli_threshold: float = 0.6, emb_threshold: float = 0.62,
              weight_nli: float = 0.7, weight_emb: float = 0.3):
    metrics = {}
    if not contexts:
        return {"faithfulness": 0.0, "relevance": 0.0, "fluency": 0.0, "hallucination_score": 1.0}
    combined_text = ""
    for c in contexts:
        if isinstance(c, dict) and "page_content" in c:
            combined_text += " " + clean_context(c["page_content"])
        elif isinstance(c, str):
            combined_text += " " + clean_context(c)
    combined_text = combined_text.strip()
    try:
        emb_ans = EMBEDDER.encode(answer, convert_to_tensor=True)
        emb_ctx = EMBEDDER.encode(combined_text, convert_to_tensor=True)
        faith = util.cos_sim(emb_ans, emb_ctx).item()
    except Exception:
        faith = 0.0
    metrics["faithfulness"] = round(float(faith), 2)
    query_norm = normalize_question(query)
    q_tokens = [w for w in query_norm.split() if w.strip()]
    if q_tokens:
        hits = sum(1 for t in q_tokens if t in answer.lower())
        metrics["relevance"] = round(hits / max(1, len(q_tokens)), 2)
    else:
        metrics["relevance"] = 0.0
    metrics["fluency"] = round(min(1.0, len(answer.split()) / 200), 2)
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    if not sentences:
        metrics["hallucination_score"] = 1.0
    else:
        unsupported = 0
        chunked = chunk_by_sentence(combined_text, max_tokens=380, overlap_tokens=50)
        for s in sentences:
            try:
                if not is_supported(s, chunked, nli_threshold, emb_threshold, weight_nli, weight_emb):
                    unsupported += 1
            except:
                unsupported += 1
        metrics["hallucination_score"] = round(unsupported / len(sentences), 2)
    return metrics
