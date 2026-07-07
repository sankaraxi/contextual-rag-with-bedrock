# ingest.py
import sys
from src.pdf_loader import load_pdf_text
from src.chunker import chunk_text
from src.contextualizer import contextualize_chunks
from src.embedding import embed_chunks
from src.vector_store import build_faiss_index, save_index
from src.bm25_store import build_bm25_index, save_bm25

def run(pdf_path):
    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text)
    records = contextualize_chunks(text, chunks)
    vectors = embed_chunks(records)

    faiss_index = build_faiss_index(vectors)
    save_index(faiss_index, records)

    bm25_index = build_bm25_index([r["contextualized_text"] for r in records])
    save_bm25(bm25_index)

    print(f"Indexed {len(chunks)} chunks.")

if __name__ == "__main__":
    run(sys.argv[1])