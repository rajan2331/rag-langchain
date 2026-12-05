"""STEP 4: Test retrieval on its own, no LLM yet.

Runs every question in eval_questions.json through the vector store and checks
whether the page you expected shows up in the top K results (a "hit").

Run:
    python step4_test_retrieval.py            # score all questions
    python step4_test_retrieval.py -v         # also print the retrieved chunks
    python step4_test_retrieval.py "your own question here"

What to look at:
    - the hit rate. That number is your baseline. Write it down.
    - for every MISS, read what came back instead. Why did it lose?
      Bad chunk? Vague question? Page not indexed at all?
    - then change ONE thing (chunk size, splitter, TOP_K, embedding model),
      re-run steps 2-4, and compare the hit rate.
"""
import json
import sys

from langchain_core.vectorstores import InMemoryVectorStore

import config


def load_store() -> InMemoryVectorStore:
    return InMemoryVectorStore.load(str(config.STORE_FILE), config.get_embeddings())


def show(results):
    for rank, (doc, score) in enumerate(results, 1):
        print(f"   {rank}. score={score:.3f}  {doc.metadata['source']}")
        snippet = doc.page_content.replace("\n", " ")[:160]
        print(f"      {snippet}...")


def main():
    store = load_store()
    args = [a for a in sys.argv[1:] if a != "-v"]
    verbose = "-v" in sys.argv

    if args:  # ad-hoc question
        q = " ".join(args)
        print(f"Q: {q}")
        show(store.similarity_search_with_score(q, k=config.TOP_K))
        return

    questions = json.loads(open("eval_questions.json").read())
    hits = 0
    for item in questions:
        results = store.similarity_search_with_score(item["question"], k=config.TOP_K)
        sources = [d.metadata["source"] for d, _ in results]
        hit = any(item["expected_page"] in s for s in sources)
        hits += hit
        print(f"[{'HIT ' if hit else 'MISS'}] {item['question']}  (want: {item['expected_page']})")
        if verbose or not hit:
            show(results)

    print(f"\nHit rate @k={config.TOP_K}: {hits}/{len(questions)} = {hits / len(questions):.0%}")
    print(f"Settings: splitter={config.SPLITTER} size={config.CHUNK_SIZE} "
          f"overlap={config.CHUNK_OVERLAP} embeddings={config.EMBEDDINGS_MODEL}")


if __name__ == "__main__":
    main()
