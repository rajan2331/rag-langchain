"""STEP 3: Embed the chunks and store them in a vector store.

Uses LangChain's InMemoryVectorStore and saves it to data/vector_store.json,
so you only pay for embeddings once. Re-run only when chunks change.

Run:
    python step3_index.py
    EMBEDDINGS_MODEL=fake python step3_index.py   # free dry run, retrieval will be garbage

What to look at after it runs:
    - how long it took and how many chunks got embedded
    - peek at one vector: it's just a long list of floats. That's all "meaning" is here.
"""
import json
import time

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

import config

BATCH = 100


def main():
    raw = json.loads(config.CHUNKS_FILE.read_text())
    docs = [Document(page_content=r["content"], metadata=r["metadata"]) for r in raw]

    embeddings = get_embeddings_or_explain()
    store = InMemoryVectorStore(embeddings)

    print(f"Embedding {len(docs)} chunks with {config.EMBEDDINGS_MODEL} ...")
    t0 = time.time()
    for i in range(0, len(docs), BATCH):
        store.add_documents(docs[i : i + BATCH])
        print(f"  {min(i + BATCH, len(docs))}/{len(docs)}")
    print(f"Done in {time.time() - t0:.1f}s")

    store.dump(str(config.STORE_FILE))
    print(f"Saved vector store to {config.STORE_FILE}")

    vec = embeddings.embed_query("what is an agent?")
    print(f"\nA query embedding has {len(vec)} dimensions. First 5: {[round(float(x), 4) for x in vec[:5]]}")


def get_embeddings_or_explain():
    try:
        return config.get_embeddings()
    except Exception as e:
        raise SystemExit(
            f"Couldn't create embeddings '{config.EMBEDDINGS_MODEL}': {e}\n"
            "Check your API key in .env, or install the provider package "
            "(e.g. pip install langchain-openai), or use EMBEDDINGS_MODEL=fake for a dry run."
        )


if __name__ == "__main__":
    main()
