from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from .chunking import split_articles
from .loader import load_pages

DB_PATH = Path(__file__).resolve().parents[2] / "chroma_db"


def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name="regulations",
        embedding_function=embeddings,       # turns text into vectors
        persist_directory=str(DB_PATH),      # saves to disk
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index():
    db = get_vectorstore()
    db.reset_collection()                    # empty it, to avoid duplicates
    db.add_documents(split_articles(load_pages()))
    return db