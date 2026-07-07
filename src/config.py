# config.py

import os
from dotenv import load_dotenv
load_dotenv()

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
CLAUDE_MODEL_ID = "us.anthropic.claude-sonnet-4-6"
TITAN_EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"
TITAN_EMBED_DIMENSIONS = 1024

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

FAISS_TOP_K = 20
BM25_TOP_K = 20
MERGED_TOP_K = 15
RERANK_TOP_K = 5