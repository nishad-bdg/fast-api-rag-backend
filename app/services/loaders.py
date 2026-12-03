"""Turn a file on disk into LangChain documents."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def _load_pdf(path: str) -> list[Document]:
    return [
        Document(page_content=page.extract_text(), metadata={"page": number})
        for number, page in enumerate(PdfReader(path).pages)
    ]


def _load_text(path: str) -> list[Document]:
    return [Document(page_content=Path(path).read_text(encoding="utf-8"))]


# add a file type by adding an entry here
LOADERS = {".pdf": _load_pdf, ".txt": _load_text, ".md": _load_text}
