# bm25_store.py
import pickle, re
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", text.lower())

def build_bm25_index(texts):
    return BM25Okapi([tokenize(t) for t in texts])

def save_bm25(bm25, path="indexes/bm25.pkl"):
    with open(path, "wb") as f:
        pickle.dump(bm25, f)

def load_bm25(path="indexes/bm25.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def search(bm25, query, top_k):
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]