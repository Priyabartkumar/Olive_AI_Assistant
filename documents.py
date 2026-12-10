import re
import fitz  # PyMuPDF
from bs4 import BeautifulSoup
from config import DOC_CHUNK_SIZE, DOC_CHUNK_OVERLAP


def extract_text(data: bytes, filename: str) -> str:
    """Extract plain text from a supported document (PDF / HTML / Markdown / text)."""
    name = filename.lower()
    if name.endswith(".pdf"):
        return _extract_pdf(data)
    if name.endswith((".html", ".htm")):
        return _extract_html(data)
    # .md, .markdown, .txt and anything else: decode as UTF-8 text
    return data.decode("utf-8", errors="ignore")


def _extract_pdf(data: bytes) -> str:
    parts = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text())
    return "\n".join(parts)


def _extract_html(data: bytes) -> str:
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def chunk_text(
    text: str,
    chunk_size: int = DOC_CHUNK_SIZE,
    overlap: int = DOC_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into paragraph-aware chunks capped at ``chunk_size`` characters.

    Paragraphs are packed together until the size budget is reached. Any single
    paragraph longer than the budget is hard-split with a sliding-window overlap
    so no sentence context is lost across the boundary.
    """
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long(para, chunk_size, overlap))
            continue

        if not current:
            current = para
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current.strip())
            current = para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _split_long(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size].strip())
        start += step
    return chunks
