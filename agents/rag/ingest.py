"""PDF ingestion with hard limits (AD-7). No Streamlit imports (AD-2)."""
from __future__ import annotations

import io
import threading
from collections import OrderedDict
from typing import Any

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from core.config import Settings


class PdfRejected(ValueError):
    """The PDF cannot be used; the message is safe to show the visitor."""


class RetrieverStore:
    """In-memory retrievers keyed by thread id, least-recently-used eviction."""

    def __init__(self, max_items: int = 20):
        self._max = max_items
        self._items: OrderedDict[str, tuple[Any, dict]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, key: str, retriever: Any, meta: dict) -> None:
        with self._lock:
            self._items[key] = (retriever, meta)
            self._items.move_to_end(key)
            while len(self._items) > self._max:
                self._items.popitem(last=False)

    def get(self, key: str | None):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key][0]
        return None

    def meta(self, key: str | None) -> dict:
        with self._lock:
            return dict(self._items[key][1]) if key in self._items else {}


STORE = RetrieverStore()


def read_pdf_pages(file_bytes: bytes, settings: Settings) -> list[Document]:
    """Validate size, page count and text, with no network call. Raises PdfRejected."""
    if not file_bytes:
        raise PdfRejected("The file is empty.")
    if len(file_bytes) > settings.max_pdf_bytes:
        raise PdfRejected(f"The PDF is larger than {settings.max_pdf_bytes // (1024 * 1024)} MB.")
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            raise PdfRejected("Password-protected PDFs are not supported.")
        if len(reader.pages) > settings.max_pdf_pages:
            raise PdfRejected(f"The PDF has more than {settings.max_pdf_pages} pages.")
        pages = [
            Document(page_content=(page.extract_text() or ""), metadata={"page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    except PdfRejected:
        raise
    except (PyPdfError, ValueError, OSError, KeyError):
        raise PdfRejected("This file could not be read as a PDF.")
    if not any(p.page_content.strip() for p in pages):
        raise PdfRejected("No text found in this PDF. Scanned or image-only PDFs need OCR first.")
    return pages


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: str, settings: Settings) -> dict:
    pages = read_pdf_pages(file_bytes, settings)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
    ).split_documents(pages)
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model, api_key=settings.openai_api_key
    )
    retriever = FAISS.from_documents(chunks, embeddings).as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )
    summary = {"filename": filename, "documents": len(pages), "chunks": len(chunks)}
    STORE._max = settings.max_rag_sessions
    STORE.put(thread_id, retriever, summary)
    return summary


def document_info(thread_id: str) -> dict:
    return STORE.meta(thread_id)
