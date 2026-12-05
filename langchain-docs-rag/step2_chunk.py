"""STEP 2: Chunk the docs.

Splits each page into chunks and saves them to data/chunks.json.

Run:
    python step2_chunk.py                      # markdown-aware splitting (default)
    SPLITTER=recursive python step2_chunk.py   # plain character splitting, to compare

What to look at after it runs:
    - the sample chunks it prints: do they read like self-contained snippets?
    - is any code block cut in half? does a chunk make sense without its page?
    - compare chunk counts and samples between the two splitters
"""
import json
import random

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

import config


def split_page(page: dict) -> list[Document]:
    base_meta = {"source": page["url"], "title": page["title"]}
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )

    if config.SPLITTER == "recursive":
        return char_splitter.split_documents([Document(page["content"], metadata=base_meta)])

    # Markdown mode: first cut on headings so each chunk knows which section it's from,
    # then cut long sections down to CHUNK_SIZE.
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    sections = header_splitter.split_text(page["content"])
    chunks = []
    for sec in sections:
        sec.metadata = {**base_meta, **sec.metadata}
        chunks.extend(char_splitter.split_documents([sec]))
    return chunks


def main():
    pages = json.loads(config.RAW_FILE.read_text())
    chunks = [c for page in pages for c in split_page(page)]

    # Prepend the page title + section path to each chunk. Small trick, big win:
    # a chunk that just says "pass it to the constructor" now also says *what* it's about.
    for c in chunks:
        trail = " > ".join(c.metadata[k] for k in ("title", "h2", "h3") if c.metadata.get(k))
        c.page_content = f"[{trail}]\n{c.page_content}"

    config.CHUNKS_FILE.write_text(json.dumps(
        [{"content": c.page_content, "metadata": c.metadata} for c in chunks],
        indent=2, ensure_ascii=False,
    ))

    sizes = [len(c.page_content) for c in chunks]
    print(f"Splitter: {config.SPLITTER}  size={config.CHUNK_SIZE} overlap={config.CHUNK_OVERLAP}")
    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    print(f"chunk length: min {min(sizes)}, avg {sum(sizes)//len(sizes)}, max {max(sizes)}")
    print(f"Saved to {config.CHUNKS_FILE}\n")

    print("=== 3 random chunks, read them! ===")
    for c in random.sample(chunks, k=min(3, len(chunks))):
        print("-" * 70)
        print(c.metadata["source"])
        print(c.page_content[:600] + ("..." if len(c.page_content) > 600 else ""))


if __name__ == "__main__":
    main()
