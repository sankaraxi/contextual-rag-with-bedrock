from src.vector_store import load_index
from src.bm25_store import load_bm25
from src.retriever import hybrid_retrieve
from src.generator import generate_answer

faiss_index, metadata = load_index()
bm25_index = load_bm25()

question = "When is alumini meeting?"
chunks = hybrid_retrieve(question, faiss_index, bm25_index, metadata)
print(generate_answer(question, chunks))