import os

from rag import build_chunks, compute_idf, save_index, tokenize, tf_idf, vec_norm

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(ROOT, "data", "contracts")
DB_PATH = os.path.join(ROOT, "storage", "index.db")
META_PATH = os.path.join(ROOT, "storage", "index_meta.json")


def main() -> None:
    chunks = build_chunks(DATA_DIR)
    if not chunks:
        print("No .txt files found in data/contracts.")
        return

    tokenized = [tokenize(c.text) for c in chunks]
    idf = compute_idf(tokenized)

    vectors = [tf_idf(tokens, idf) for tokens in tokenized]
    norms = [vec_norm(v) for v in vectors]

    save_index(DB_PATH, META_PATH, chunks, idf, vectors, norms)
    print(f"Indexed {len(chunks)} chunks from {DATA_DIR}")
    print(f"DB: {DB_PATH}")
    print(f"Meta: {META_PATH}")


if __name__ == "__main__":
    main()

