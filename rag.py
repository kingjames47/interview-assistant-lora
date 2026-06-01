"""
RAG Pipeline — document ingestion + retrieval using ChromaDB
Supports: .pdf, .txt, .md files
Usage:
    from rag import RAGPipeline
    rag = RAGPipeline()
    rag.ingest("./docs")        # index all files in a folder
    context = rag.retrieve("Tell me about system design")
"""

import os
import glob
from typing import List

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_PATH     = "./chroma_db"
COLLECTION_NAME = "interview_docs"
CHUNK_SIZE      = 512
CHUNK_OVERLAP   = 64
TOP_K           = 4
EMBED_MODEL     = "all-MiniLM-L6-v2"   # local, no API needed


class RAGPipeline:
    def __init__(self):
        self.client     = chromadb.PersistentClient(path=CHROMA_PATH)
        self.embed_fn   = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        print(f"ChromaDB ready → {self.collection.count()} docs indexed")

    # ── Ingest ─────────────────────────────────────────────────────────────────
    def ingest(self, path: str):
        """Ingest all .txt / .md / .pdf files from a folder or single file."""
        files = (
            glob.glob(f"{path}/**/*.txt",  recursive=True) +
            glob.glob(f"{path}/**/*.md",   recursive=True) +
            glob.glob(f"{path}/**/*.pdf",  recursive=True)
            if os.path.isdir(path) else [path]
        )
        if not files:
            print(f"No documents found at {path}")
            return

        docs, ids, metas = [], [], []
        for fpath in files:
            raw = self._read_file(fpath)
            if not raw:
                continue
            chunks = self.splitter.split_text(raw)
            for i, chunk in enumerate(chunks):
                uid = f"{os.path.basename(fpath)}_chunk{i}"
                docs.append(chunk)
                ids.append(uid)
                metas.append({"source": fpath, "chunk": i})

        if docs:
            self.collection.upsert(documents=docs, ids=ids, metadatas=metas)
            print(f"Ingested {len(docs)} chunks from {len(files)} file(s)")

    def _read_file(self, path: str) -> str:
        ext = path.lower().split(".")[-1]
        try:
            if ext in ("txt", "md"):
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
            elif ext == "pdf":
                import fitz   # pymupdf
                doc  = fitz.open(path)
                text = "\n".join(page.get_text() for page in doc)
                doc.close()
                return text
        except Exception as e:
            print(f"Could not read {path}: {e}")
        return ""

    # ── Retrieve ───────────────────────────────────────────────────────────────
    def retrieve(self, query: str, top_k: int = TOP_K) -> str:
        """Return top-k relevant chunks as a single context string."""
        if self.collection.count() == 0:
            return ""   # no docs indexed — model answers from fine-tune only

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
        )
        chunks = results["documents"][0]
        return "\n\n---\n\n".join(chunks)

    def clear(self):
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embed_fn,
        )
        print("ChromaDB collection cleared")


if __name__ == "__main__":
    rag = RAGPipeline()
    # Quick test — index any .txt files in current dir
    rag.ingest(".")
    ctx = rag.retrieve("What is the STAR method?")
    print("Retrieved context:\n", ctx[:500] if ctx else "(empty — no docs indexed)")
