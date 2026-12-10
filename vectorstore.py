import chromadb
from sentence_transformers import SentenceTransformer

from chunker import chunk_docs

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DB_PATH = "chroma_db"
COLLECTION = "discord_docs"

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index():
    client = chromadb.PersistentClient(path=DB_PATH)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = get_collection()

    chunks = chunk_docs()
    texts = [c["text"] for c in chunks]
    embeddings = get_model().encode(texts, normalize_embeddings=True, show_progress_bar=True)

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[{k: c[k] for k in ("source", "url", "title", "section")} for c in chunks],
    )
    return collection.count()


def chunk_position(chunk_id):
    return int(chunk_id.rsplit("#", 1)[1])


def full_section(collection, source, section):
    result = collection.get(where={"$and": [{"source": source}, {"section": section}]})
    parts = sorted(zip(result["ids"], result["documents"]), key=lambda p: chunk_position(p[0]))
    texts = [text for _, text in parts]
    return "\n".join([texts[0]] + [text.split("\n", 1)[1] for text in texts[1:]])


def search(query, k=4):
    collection = get_collection()
    embedding = get_model().encode([QUERY_PREFIX + query], normalize_embeddings=True)
    result = collection.query(query_embeddings=embedding.tolist(), n_results=k)
    hits = []
    seen = set()
    for meta, distance in zip(result["metadatas"][0], result["distances"][0]):
        key = (meta["source"], meta["section"])
        if key in seen:
            continue
        seen.add(key)
        text = full_section(collection, meta["source"], meta["section"])
        hits.append({"text": text, "distance": round(distance, 3), **meta})
    return hits


if __name__ == "__main__":
    print(f"Indexed {build_index()} chunks into {DB_PATH}/\n")
    for question in [
        "My Activity gets blocked by Content Security Policy when fetching my external backend API",
        "What are Linked Roles in Discord?",
    ]:
        print(f"Q: {question}")
        for hit in search(question):
            print(f"  {hit['distance']}  {hit['section']}")
        print()
