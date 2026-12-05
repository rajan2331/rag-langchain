# langchain-docs-rag

A learning project: a chatbot that answers questions using the official LangChain docs.
Steps 1-4 build the index and test retrieval (no LLM). Step 5 adds the LLM: a plain RAG chain.

Everything runs on **free** models by default: Google Gemini for embeddings
(`gemini-embedding-001`) and chat (`gemini-flash-latest`). One free key from
https://aistudio.google.com/apikey covers both, no credit card needed.

## Setup

In Codespaces the devcontainer installs everything. Locally:

    pip install -r requirements.txt
    cp .env.example .env      # put your free GOOGLE_API_KEY in it

## Run the steps in order

    python step1_load.py              # fetch docs pages as markdown -> data/raw_docs.json
    python step2_chunk.py             # split into chunks             -> data/chunks.json
    python step3_index.py             # embed + store                 -> data/vector_store.json
    python step4_test_retrieval.py    # score retrieval on eval_questions.json
    python step5_rag_chain.py         # chat with the docs (or pass a question, or --eval)

Each script prints what to look at. Read the docstring at the top of each file before running it.

Cost: $0 on the Gemini free tier. Free tiers have per-minute limits, so `--eval` in step 5 pauses
between questions, and the clients retry automatically on "429 Too Many Requests".
Free dry run of the plumbing with no API calls: `EMBEDDINGS_MODEL=fake CHAT_MODEL=fake`
(retrieval and answers will be meaningless).

Switching models: set `EMBEDDINGS_MODEL` / `CHAT_MODEL` in `.env` (options are listed in config.py).
If you change the embeddings model you must re-run step 3, because the store holds vectors from
the old model and steps 4-5 embed your question with the new one.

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
- Step 5 is a "2-step" chain: always exactly one retrieval, then one LLM call. Read its docstring
  for what to try (unanswerable questions, step 4 misses, follow-up questions).
- Next up (steps 6+): a RAG agent with `create_agent` and a search tool, then memory,
  citations, and evals in LangSmith.
