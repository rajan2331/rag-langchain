"""STEP 5: A plain RAG chain: retrieve -> stuff into a prompt -> LLM writes the answer.

This is the classic "2-step RAG": every question triggers exactly ONE retrieval,
whether it needs it or not, and the model can't search again if the first
results were bad. Step 6 (the agent) removes both limits. Feel them here first.

Run:
    python step5_rag_chain.py "How do I add memory to an agent?"   # one question
    python step5_rag_chain.py                                      # chat loop (Ctrl+C to quit)
    python step5_rag_chain.py --eval                               # answer every eval question
    CHAT_MODEL=fake python step5_rag_chain.py "test"               # free plumbing test, no API calls

What to look at:
    - Does the answer only use the retrieved context, and cite it with [n]?
    - Ask something the docs DON'T cover ("What's the capital of France?").
      Does it say it doesn't know, or does it make something up?
    - Find a question where retrieval MISSED in step 4. What does the LLM do with bad context?
      This is the key lesson: the answer can't be better than what was retrieved.
    - Ask a follow-up like "and how do I make it persistent?". It fails: the chain has no
      memory, and "it" means nothing to the retriever. (Fixed in later steps.)
"""
import json
import sys
import time

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

import config

# The prompt is the whole "glue" of a RAG chain. Experiment with it!
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that answers questions about the LangChain Python library.\n"
     "Answer ONLY using the numbered context snippets below, which come from the official docs.\n"
     "- Cite the snippets you used like [1] or [2][3].\n"
     "- Include short code examples when the context has them.\n"
     "- If the context doesn't contain the answer, say you couldn't find it in the docs. "
     "Do not make up APIs.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def format_context(docs: list[Document]) -> str:
    """Number each chunk so the model can cite it, and we can map [n] back to a URL."""
    return "\n\n".join(
        f"[{i}] (source: {d.metadata['source']})\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


def build_chain():
    store = InMemoryVectorStore.load(str(config.STORE_FILE), config.get_embeddings())
    retriever = store.as_retriever(search_kwargs={"k": config.TOP_K})
    # LCEL: the "|" pipes the output of one step into the next.
    # prompt (dict -> messages) | model (messages -> AIMessage) | parser (AIMessage -> str)
    generate = PROMPT | config.get_chat_model() | StrOutputParser()

    def answer(question: str) -> tuple[str, list[Document]]:
        docs = retriever.invoke(question)                                       # 1. retrieve
        text = generate.invoke({"context": format_context(docs), "question": question})  # 2. generate
        return text, docs

    return answer


def print_answer(question: str, text: str, docs: list[Document]):
    print(f"\nQ: {question}\n")
    print(text.strip())
    print("\nSources:")
    for i, d in enumerate(docs, 1):
        section = " > ".join(d.metadata[k] for k in ("h2", "h3") if d.metadata.get(k))
        print(f"  [{i}] {d.metadata['source']}" + (f"  ({section})" if section else ""))
    print("-" * 70)


def main():
    if not config.STORE_FILE.exists():
        raise SystemExit(f"{config.STORE_FILE} not found. Run steps 1-3 first.")
    answer = build_chain()
    args = [a for a in sys.argv[1:] if a != "--eval"]

    if "--eval" in sys.argv:
        # Free tiers allow only a few requests per minute, so go slowly.
        for item in json.loads(open("eval_questions.json").read()):
            print_answer(item["question"], *answer(item["question"]))
            time.sleep(0 if config.CHAT_MODEL == "fake" else 6)
    elif args:
        q = " ".join(args)
        print_answer(q, *answer(q))
    else:
        print(f"Chatting with {config.CHAT_MODEL} over the LangChain docs. Ctrl+C to quit.")
        try:
            while q := input("\nYou: ").strip():
                print_answer(q, *answer(q))
        except (KeyboardInterrupt, EOFError):
            print()


if __name__ == "__main__":
    main()
