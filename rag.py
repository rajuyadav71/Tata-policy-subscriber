"""Chunking, embedding (Chroma, cosine) and retrieval over the policy files."""
import glob
import os

POLICY_DIR = os.path.join("data", "policies")
EMBEDDER = "not built yet"
_default = {}


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters starting every size-overlap characters.

    A start position is used only while start + overlap < len(text), so no chunk is only already-covered text."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policies():
    """Return {file name: text} for every .txt file in data/policies, in alphabetical order."""
    return {os.path.basename(p): open(p, encoding="utf-8").read() for p in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt")))}


def build_collection(size=400, overlap=60, name="policies"):
    """Chunk all policies, embed them with all-MiniLM-L6-v2 and store them in an in-memory Chroma collection (cosine distance)."""
    global EMBEDDER
    import chromadb
    from chromadb.utils import embedding_functions
    try:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        EMBEDDER = "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
    except Exception:                                   # e.g. PyTorch cannot be installed: same model through ONNX
        ef = embedding_functions.ONNXMiniLM_L6_V2()
        EMBEDDER = "ONNXMiniLM_L6_V2"
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    try:
        col = client.create_collection(name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        col = client.create_collection(name, embedding_function=ef, metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}-{i}"); docs.append(ch); metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(query, k=3, collection=None):
    """Return the k nearest chunks as dicts with source, similarity (1 - cosine distance) and text."""
    if collection is None:
        if "col" not in _default:
            _default["col"] = build_collection()
        collection = _default["col"]
    res = collection.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]
