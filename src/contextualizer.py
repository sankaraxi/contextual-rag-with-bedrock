# contextualizer.py
from src.bedrock import invoke_claude
from tqdm import tqdm

PROMPT = """<document>
{full_document}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Give a short, succinct context (1-2 sentences) to situate this chunk within
the overall document, for the purpose of improving search retrieval.
Answer only with the context, nothing else."""

def contextualize_chunks(full_document, chunks):
    results = []
    for idx, chunk in enumerate(tqdm(chunks)):
        prompt = PROMPT.format(full_document=full_document, chunk=chunk)
        context = invoke_claude(prompt, max_tokens=150)
        results.append({
            "chunk_id": idx,
            "original_chunk": chunk,
            "context": context,
            "contextualized_text": f"{context}\n\n{chunk}",
        })
    return results