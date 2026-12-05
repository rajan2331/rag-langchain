"""Shared settings for all steps. Change things here, not inside the step scripts."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path("data")
RAW_FILE = DATA_DIR / "raw_docs.json"        # output of step 1
CHUNKS_FILE = DATA_DIR / "chunks.json"       # output of step 2
STORE_FILE = DATA_DIR / "vector_store.json"  # output of step 3

BASE_URL = "https://docs.langchain.com"

# Step 1: which pages to index. Start small (~20 pages) so runs are fast and cheap.
# Every docs page has a clean markdown version at BASE_URL + path + ".md".
DOC_PATHS = [
    "/oss/python/langchain/overview",
    "/oss/python/langchain/quickstart",
    "/oss/python/langchain/agents",
    "/oss/python/langchain/models",
    "/oss/python/langchain/messages",
    "/oss/python/langchain/tools",
    "/oss/python/langchain/short-term-memory",
    "/oss/python/langchain/long-term-memory",
    "/oss/python/langchain/streaming",
    "/oss/python/langchain/structured-output",
    "/oss/python/langchain/middleware",
    "/oss/python/langchain/guardrails",
    "/oss/python/langchain/runtime",
    "/oss/python/langchain/context-engineering",
    "/oss/python/langchain/human-in-the-loop",
    "/oss/python/langchain/retrieval",
    "/oss/python/langchain/chunking",
    "/oss/python/langchain/retrieval-optimization",
    "/oss/python/langchain/knowledge-base",
    "/oss/python/langchain/rag",
    "/oss/python/langchain/sql-agent",
]

# Step 1 --discover mode: crawl llms.txt and keep URLs under these prefixes.
DISCOVER_PREFIXES = ["/oss/python/langchain/"]
DISCOVER_MAX_PAGES = 60

# Step 2: chunking. These two numbers are your first experiment knobs.
SPLITTER = os.getenv("SPLITTER", "markdown")  # "markdown" or "recursive"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Step 3: embeddings. "provider:model" string for langchain's init_embeddings, e.g.
#   openai:text-embedding-3-small      (needs OPENAI_API_KEY, paid but tiny cost)
#   google_genai:gemini-embedding-001  (needs GOOGLE_API_KEY, free tier)
#   fake                               (random vectors, free; only for testing the plumbing)
# Steps 4+ must use the SAME embeddings model that built the store: change it -> re-run step 3.
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "google_genai:gemini-embedding-001")

# Step 4: how many chunks to retrieve per question.
TOP_K = 4

# Step 5+: the chat model that writes answers. "provider:model" for init_chat_model.
#   google_genai:gemini-flash-latest  (default; free tier, get a key at aistudio.google.com)
#   groq:llama-3.3-70b-versatile      (also free tier; pip install langchain-groq, GROQ_API_KEY)
#   openai:gpt-4.1-mini               (paid)
#   fake                              (canned reply, free; only for testing the plumbing)
# "-latest" is an alias that always points at Google's current Flash model.
CHAT_MODEL = os.getenv("CHAT_MODEL", "google_genai:gemini-flash-latest")


def get_embeddings():
    if EMBEDDINGS_MODEL == "fake":
        from langchain_core.embeddings import DeterministicFakeEmbedding
        return DeterministicFakeEmbedding(size=256)
    from langchain.embeddings import init_embeddings
    return init_embeddings(EMBEDDINGS_MODEL)


def get_chat_model():
    if CHAT_MODEL == "fake":
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        return FakeListChatModel(responses=["(fake model) This is where the answer would go [1]."])
    from langchain.chat_models import init_chat_model
    # temperature=0: same question -> (nearly) same answer, which makes experiments comparable.
    # max_retries: free tiers have low per-minute limits; back off and retry on 429s.
    return init_chat_model(CHAT_MODEL, temperature=0, max_retries=6)
