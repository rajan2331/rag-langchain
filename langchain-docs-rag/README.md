# langchain-docs-rag

A learning project: a chatbot that answers questions using the official LangChain docs.
This repo covers steps 1-4 (the indexing pipeline + testing retrieval). No LLM yet, on purpose.

## Setup

In Codespaces the devcontainer installs everything. Locally:

    pip install -r requirements.txt
    cp .env.example .env      # put your OPENAI_API_KEY in it

## Run the steps in order

    python step1_load.py              # fetch docs pages as markdown -> data/raw_docs.json
    python step2_chunk.py             # split into chunks             -> data/chunks.json
    python step3_index.py             # embed + store                 -> data/vector_store.json
    python step4_test_retrieval.py    # score retrieval on eval_questions.json

Each script prints what to look at. Read the docstring at the top of each file before running it.

Cost: ~20 pages is a few hundred chunks; embedding them with text-embedding-3-small costs well under 1 cent.
Free dry run of the plumbing: `EMBEDDINGS_MODEL=fake` for steps 3 and 4 (the scores will be meaningless).

## The experiment loop (the real learning)

1. Run step 4 and write down the hit rate. That's your baseline.
2. Read every MISS. Figure out *why* it missed.
3. Change ONE thing in config.py (CHUNK_SIZE, SPLITTER, TOP_K, EMBEDDINGS_MODEL, or the page list).
4. Re-run from the earliest step affected (chunking change -> step 2; embedding change -> step 3; TOP_K -> step 4 only).
5. Compare. Keep a little log in NOTES.md:

        | change                 | hit rate |
        |------------------------|----------|
        | baseline md/1000/200   | 11/15    |
        | recursive splitter     | ...      |

Also add your own questions to eval_questions.json, especially ones you'd really ask.

## Notes

- If a page in DOC_PATHS 404s, the docs were reorganised. Step 1 skips it and prints the failure.
  Fix the path, or try `python step1_load.py --discover` to crawl llms.txt instead.
- Next up (steps 5+): a plain RAG chain, then a RAG agent with `create_agent` and a search tool,
  then memory, citations, and evals in LangSmith.
