import asyncio
import requests
from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import CrawlerRunConfig, BrowserConfig
from chromadb import PersistentClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain.text_splitter import RecursiveCharacterTextSplitter
from core.constants import EMBEDDING_MODEL, OLLAMA_MODEL, OLLAMA_API_URL
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Chroma setup
chroma_client = PersistentClient(path="./storage/chroma_storage")
embedding_func = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

class WebsiteAgent:
    def __init__(self):
        print("Using Ollama API URL:", OLLAMA_API_URL)
        print("Using Ollama model:", OLLAMA_MODEL)
        self.important_keywords = ["earthquake", "quake", "flood", "fire", "hurricane", "accident", "storm", "disaster", "emergency"]

    async def _crawl_async(self, url):
        browser_cfg = BrowserConfig()
        run_cfg = CrawlerRunConfig(exclude_all_images=True, remove_overlay_elements=True, process_iframes=True)
        async with AsyncWebCrawler(config=browser_cfg) as crawler:
            result = await crawler.arun(url=url, config=run_cfg)
            if not result.success:
                raise Exception(f"Crawl failed: {result.error_message}")
            return result.markdown or result.raw_html or ""

    def crawl_and_store(self, url: str, collection_name: str):
        text = asyncio.run(self._crawl_async(url))

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(text)

        embeddings = embedding_func(chunks)

        collection = chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_func
        )
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"{collection_name}_chunk_{i}" for i in range(len(chunks))],
            metadatas=[{"source_url": url} for _ in range(len(chunks))]
        )
        return chunks

    def predict(self, tweet_text, image_path=None):
        keywords_found = [word for word in self.important_keywords if word in tweet_text.lower()]
        hashtags = [word for word in tweet_text.split() if word.startswith("#")]
        highlighted_text = tweet_text
        if keywords_found:
            highlighted_text += " Related keywords: " + ", ".join(keywords_found)
        if hashtags:
            highlighted_text += " Related hashtags: " + ", ".join(hashtags)

        few_shot_examples = (
            "Tweet: 'Massive earthquake in California causes damages.' Label: 1\n"
            "Tweet: 'Floods disrupt traffic and damage homes.' Label: 2\n"
            "Tweet: 'Hurricane warning issued in coastal regions.' Label: 3\n"
            "Tweet: 'Fire breaks out at a downtown warehouse.' Label: 4\n"
            "Tweet: 'Multiple accidents reported on highway.' Label: 5\n"
            "Tweet: 'Severe storm disrupts power in several areas.' Label: 6\n"
        )

        system_prompt = (
            "You are a helpful assistant that classifies disaster-related content into categories. "
            "The categories are: "
            "0 = Unknown, "
            "1 = Earthquake, "
            "2 = Flood, "
            "3 = Hurricane, "
            "4 = Fire, "
            "5 = Accident, "
            "6 = Other disasters. "
            "Here are some examples:\n"
            f"{few_shot_examples}"
            "Classify the following tweet:"
        )

        user_prompt = (
            f"<content> {highlighted_text} <content>\n"
            f"Image Description: {image_path if image_path else 'No image provided'}\n"
            "Please classify this tweet and provide reasoning.\n"
            "Output format:\nLabel: <number>\nReason: <short explanation>"
        )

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
                content = response.json()["message"]["content"].strip()
                lines = content.splitlines()
                label_line = next((line for line in lines if "Label:" in line), "")
                result = ''.join(filter(str.isdigit, label_line)) or "0"
                return int(result)
            else:
                return f"[LLM Error: {response.status_code} {response.text}]"
        except Exception as e:
            return f"[LLM Exception: {str(e)}]"
