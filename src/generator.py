# generator.py
from src.bedrock import invoke_claude

SYSTEM = """You are an personal assistant. Answer ONLY from the provided
context. If the answer isn't there, say "I don't know"."""

def generate_answer(question, chunks):
    context = "\n\n---\n\n".join(c["original_chunk"] for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
    return invoke_claude(prompt, system=SYSTEM)