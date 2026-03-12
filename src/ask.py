import os
import sys

from llm import generate_answer
from rag import search

ROOT = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(ROOT, "storage", "index.db")
META_PATH = os.path.join(ROOT, "storage", "index_meta.json")


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python src/ask.py "Your question here"')
        return

    query = " ".join(sys.argv[1:]).strip()
    results = search(query, DB_PATH, META_PATH, top_k=3)
    if not results:
        print("No relevant matches found.")
        return

    chunks = [chunk for _, chunk in results]
    answer = generate_answer(query, chunks)

    print("Answer (not legal advice):")
    print(f"Question: {query}")
    print("")
    print(answer)
    print("")
    print("Citations:")
    for score, chunk in results:
        print(f"- Source: {chunk.source} (chunk {chunk.index}, score {score:.3f})")
        print(f"  {chunk.text.replace('\\n', ' ')}")
        print("")


if __name__ == "__main__":
    main()
