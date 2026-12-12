import io

import pytest
from pypdf import PdfWriter

from agents.rag.ingest import PdfRejected, ingest_pdf, read_pdf_pages
from core.config import Settings


def blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_blank_pdf_rejected_before_any_embedding_call():
    # No API key is configured, so reaching the embedding step would fail differently.
    with pytest.raises(PdfRejected, match="No text found"):
        ingest_pdf(blank_pdf(1), "t:rag", "blank.pdf", Settings())


def test_too_many_pages_rejected():
    with pytest.raises(PdfRejected, match="pages"):
        read_pdf_pages(blank_pdf(3), Settings(max_pdf_pages=2))


def test_oversized_and_empty_and_garbage_rejected():
    with pytest.raises(PdfRejected, match="larger"):
        read_pdf_pages(b"x" * 20, Settings(max_pdf_bytes=10))
    with pytest.raises(PdfRejected):
        read_pdf_pages(b"", Settings())
    with pytest.raises(PdfRejected, match="could not be read"):
        read_pdf_pages(b"this is not a pdf", Settings())
