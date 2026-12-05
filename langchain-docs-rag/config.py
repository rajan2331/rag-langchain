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
#   openai:text-embedding-3-small   (needs OPENAI_API_KEY)
#   google_genai:text-embedding-004 (needs GOOGLE_API_KEY + langchain-google-genai)
#   fake                            (random vectors, free; only for testing the plumbing)
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "openai:text-embedding-3-small")

# Step 4: how many chunks to retrieve per question.
TOP_K = 4


def get_embeddings():
    if EMBEDDINGS_MODEL == "fake":
        from langchain_core.embeddings import DeterministicFakeEmbedding
        return DeterministicFakeEmbedding(size=256)
    from langchain.embeddings import init_embeddings
    return init_embeddings(EMBEDDINGS_MODEL)
