# embedding.py
import numpy as np
from src.bedrock import embed_text
from tqdm import tqdm

def embed_chunks(records):
    vectors = [embed_text(r["contextualized_text"]) for r in tqdm(records)]
    return np.array(vectors, dtype="float32")

def embed_query(query):
    return np.array([embed_text(query)], dtype="float32")