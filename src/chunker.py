# chunker.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src import config

def chunk_text(full_text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(full_text)