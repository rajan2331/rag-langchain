"""STEP 1: Load the docs.

Fetches each page's markdown version and saves it as a list of
{"url", "title", "content"} records in data/raw_docs.json.

Run:
    python step1_load.py              # use the curated DOC_PATHS list in config.py
    python step1_load.py --discover   # crawl llms.txt and pick pages by prefix

What to look at after it runs:
    - how many pages loaded, and their sizes (very small = probably an error page)
    - open data/raw_docs.json and read one page; this is exactly what your RAG "knows"
"""
import json
import re
import sys
import time

import requests

import config

HEADERS = {"User-Agent": "rag-learning-project/0.1"}


def fetch(url: str) -> str | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        return r.text
    except requests.RequestException as e:
        print(f"  !! failed {url}: {e}")
        return None


def discover_urls() -> list[str]:
    """llms.txt is an index of indexes: entries link either to more .txt
    indexes or to .md pages. Walk it breadth-first and collect .md pages."""
    link_re = re.compile(r"\((https://docs\.langchain\.com/[^)\s]+)\)")
    to_visit, seen, pages = [f"{config.BASE_URL}/llms.txt"], set(), []
    while to_visit and len(pages) < config.DISCOVER_MAX_PAGES:
        index_url = to_visit.pop(0)
        if index_url in seen:
            continue
        seen.add(index_url)
        text = fetch(index_url) or ""
        for link in link_re.findall(text):
            if link.endswith(".txt"):
                to_visit.append(link)
            elif link.endswith(".md"):
                path = link.removeprefix(config.BASE_URL)
                if any(path.startswith(p) for p in config.DISCOVER_PREFIXES) and link not in pages:
                    pages.append(link)
    return pages[: config.DISCOVER_MAX_PAGES]


def title_of(markdown: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    return m.group(1).strip() if m else fallback


def main():
    if "--discover" in sys.argv:
        print("Discovering pages from llms.txt ...")
        urls = discover_urls()
    else:
        urls = [f"{config.BASE_URL}{p}.md" for p in config.DOC_PATHS]
    print(f"{len(urls)} pages to fetch\n")

    docs = []
    for url in urls:
        text = fetch(url)
        if not text:
            continue
        # Store the human-readable URL (without .md) so citations open the normal page.
        page_url = url.removesuffix(".md")
        docs.append({"url": page_url, "title": title_of(text, page_url), "content": text})
        print(f"  ok  {len(text):>7,} chars  {page_url}")
        time.sleep(0.2)  # be polite

    config.DATA_DIR.mkdir(exist_ok=True)
    config.RAW_FILE.write_text(json.dumps(docs, indent=2, ensure_ascii=False))
    total = sum(len(d["content"]) for d in docs)
    print(f"\nSaved {len(docs)} pages ({total:,} chars) to {config.RAW_FILE}")


if __name__ == "__main__":
    main()
