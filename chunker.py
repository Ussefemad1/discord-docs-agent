from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from cleaner import clean_docs

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]

header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS)
size_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def heading_path(doc, metadata):
    parts = [doc["title"]]
    parts.extend(metadata[key] for _, key in HEADERS if key in metadata)
    return " > ".join(parts)


def chunk_doc(doc):
    chunks = []
    for section in header_splitter.split_text(doc["text"]):
        path = heading_path(doc, section.metadata)
        content = section.page_content.replace("  \n", "\n")
        for piece in size_splitter.split_text(content):
            chunks.append({
                "id": f"{doc['source']}#{len(chunks)}",
                "text": f"[{path}]\n{piece}",
                "source": doc["source"],
                "url": doc["url"],
                "title": doc["title"],
                "section": path,
            })
    return chunks


def chunk_docs():
    chunks = []
    for doc in clean_docs():
        chunks.extend(chunk_doc(doc))
    return chunks


if __name__ == "__main__":
    chunks = chunk_docs()
    sizes = [len(c["text"]) for c in chunks]
    print(f"{len(chunks)} chunks")
    print(f"size: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}\n")
    for chunk in chunks:
        if "URL Mapping" in chunk["section"]:
            print(chunk["id"])
            print(chunk["text"][:600])
            print("-" * 60)
            break
