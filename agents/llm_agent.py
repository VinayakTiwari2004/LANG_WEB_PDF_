# agents/llm_agent.py
import re
import requests
from core.constants import OLLAMA_API_URL, OLLAMA_MODEL

SYSTEM_PROMPT = """You are a strict RAG assistant.
- ONLY use the provided context.
- Do NOT add external knowledge.
- If context is insufficient, reply exactly with:
"⚠️ Not Supported by Context"
"""

USER_PROMPT_TEMPLATE = """
<context>
{context}
</context>

User Question: {question}

Instructions:
- Use ONLY the above context.
- If the answer cannot be found in the context, reply:
"⚠️ Not Supported by Context"
- Answer should be detailed (min 200-300 words if context allows).
- Cite source headers included in the context (e.g. [source: ...]).
"""

# ✅ Max context length to avoid tensor/memory issues
MAX_CONTEXT_CHARS = 3000

def query_local_llm(context: str, user_query: str) -> str:
    if not context:
        return "⚠️ Not Supported by Context"

    # ✅ fuzzy check instead of strict substring
    pattern = re.compile(re.escape(user_query), re.IGNORECASE)
    if not pattern.search(context):
        # fallback: check word by word
        query_words = user_query.lower().split()
        if not any(q in context.lower() for q in query_words):
            return "⚠️ Not Supported by Context"

    # ✅ truncate context safely
    safe_context = context[:MAX_CONTEXT_CHARS]

    user_prompt = USER_PROMPT_TEMPLATE.format(context=safe_context, question=user_query)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = requests.post(
            url=OLLAMA_API_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.2,     # little creativity
                    "num_predict": 256,     # avoid OOM
                    "num_ctx": 2048,        # safe window
                    "top_p": 0.9,
                    "repeat_penalty": 1.05
                }
            },
            timeout=180
        )

        if response.ok:
            return response.json()["message"]["content"].strip()
        else:
            return f"Ollama API error: {response.status_code} {response.text}"
    except Exception as e:
        return f"[LLM query failed: {str(e)}]"
