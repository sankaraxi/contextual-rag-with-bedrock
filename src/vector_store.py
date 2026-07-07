# vector_store.py
import faiss
import numpy as np
import pickle

def normalize(v):
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / norms

def build_faiss_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine on normalized vecs
    index.add(normalize(vectors))
    return index

def save_index(index, metadata, index_path="indexes/faiss.index", meta_path="indexes/metadata.pkl"):
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)

def load_index(index_path="indexes/faiss.index", meta_path="indexes/metadata.pkl"):
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

def search(index, query_vector, top_k):
    scores, indices = index.search(normalize(query_vector), top_k)
    return scores[0], indices[0]