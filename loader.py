from pathlib import Path

DOCS_ROOT = Path("discord-api-docs/developers")
SECTIONS = ["activities", "tutorials"]


def find_mdx_files():
    files = []
    for section in SECTIONS:
        files.extend(sorted((DOCS_ROOT / section).rglob("*.mdx")))
    return files


def load_docs():
    docs = []
    for path in find_mdx_files():
        docs.append({
            "source": path.relative_to(DOCS_ROOT).as_posix(),
            "text": path.read_text(encoding="utf-8"),
        })
    return docs


if __name__ == "__main__":
    docs = load_docs()
    print(f"Loaded {len(docs)} files\n")
    for doc in docs:
        print(f"{len(doc['text']):>7,} chars  {doc['source']}")
