# retriever.py
from src.embedding import embed_query
from src import vector_store, bm25_store
from src import config

def rrf_merge(faiss_ids, bm25_ids, k=15, rrf_k=60):
    scores = {}
    for rank, cid in enumerate(faiss_ids):
        scores[cid] = scores.get(cid, 0) + 1 / (rrf_k + rank + 1)
    for rank, cid in enumerate(bm25_ids):
        scores[cid] = scores.get(cid, 0) + 1 / (rrf_k + rank + 1)
    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [cid for cid, _ in merged[:k]]

def hybrid_retrieve(query, faiss_index, bm25_index, metadata):
    query_vec = embed_query(query)
    _, faiss_indices = vector_store.search(faiss_index, query_vec, config.FAISS_TOP_K)
    faiss_ids = [int(i) for i in faiss_indices if i != -1]

    bm25_results = bm25_store.search(bm25_index, query, config.BM25_TOP_K)
    bm25_ids = [idx for idx, _ in bm25_results]

    merged_ids = rrf_merge(faiss_ids, bm25_ids, config.MERGED_TOP_K)
    return [metadata[i] for i in merged_ids]