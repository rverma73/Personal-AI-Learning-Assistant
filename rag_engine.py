"""
rag_engine.py
--------------
Core RAG (Retrieval-Augmented Generation) logic for the Personal AI Learning Assistant.

Pipeline:
  1. Ingest documents (PDF / TXT) -> split into chunks
  2. Embed chunks using a local sentence-transformers model (no API cost)
  3. Store embeddings in ChromaDB (persisted locally on disk)
  4. On a user query -> embed query -> retrieve top-k similar chunks
  5. Feed retrieved chunks + query into an LLM (Groq) to generate a grounded answer
"""

import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.schema import Document

CHROMA_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, runs locally (no API key)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


class RAGEngine:
    def __init__(self, groq_api_key: str, collection_name: str = "learning_assistant"):
        self.collection_name = collection_name
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )
        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.1-8b-instant",
            temperature=0.2,
            max_tokens=1024,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ---------- Ingestion ----------

    def load_file(self, file_path: str) -> List[Document]:
        """Load a single file (PDF or TXT) into LangChain Document objects."""
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}. Only .pdf and .txt supported.")
        return loader.load()

    def ingest_file(self, file_path: str) -> int:
        """
        Load, chunk, embed, and store a file in the vector DB.
        Returns the number of chunks added.
        """
        docs = self.load_file(file_path)
        # tag each doc with its source filename for citation later
        source_name = Path(file_path).name
        for d in docs:
            d.metadata["source"] = source_name

        chunks = self.text_splitter.split_documents(docs)
        if not chunks:
            return 0

        self.vectorstore.add_documents(chunks)
        return len(chunks)

    def clear_collection(self):
        """Wipe the vector store (start fresh)."""
        self.vectorstore.delete_collection()
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )

    def doc_count(self) -> int:
        try:
            return self.vectorstore._collection.count()
        except Exception:
            return 0

    # ---------- Retrieval + Answering ----------

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        return self.vectorstore.similarity_search(query, k=k)

    def answer_question(self, query: str, k: int = 4) -> dict:
        """
        Retrieve relevant chunks and generate a grounded answer.
        Returns dict with 'answer' and 'sources' (list of source filenames + snippet).
        """
        retrieved_docs = self.retrieve(query, k=k)

        if not retrieved_docs:
            return {
                "answer": "I don't have any study material loaded yet, or nothing relevant "
                          "was found. Please upload your notes/PDFs first.",
                "sources": [],
            }

        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in retrieved_docs
        )

        prompt = f"""You are a helpful study assistant. Answer the question using ONLY the
context below, which comes from the student's own notes and textbooks. If the answer
isn't contained in the context, say so honestly instead of making things up.

Context:
{context}

Question: {query}

Answer clearly and concisely. Cite which source(s) you used at the end."""

        response = self.llm.invoke(prompt)

        sources = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "snippet": doc.page_content[:200] + "...",
            }
            for doc in retrieved_docs
        ]

        return {"answer": response.content, "sources": sources}
