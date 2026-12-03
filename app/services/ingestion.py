from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import TextSplitter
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


class IngestionService:
    def __init__(self, vector_store: VectorStore, splitter: TextSplitter):
        self.vector_store = vector_store
        self.splitter = splitter

    def ingest(self, path: str, filename: str) -> int:
        """Load, split and store one file. Raises ValueError if it can't be used."""
        loader = LOADERS.get(Path(filename).suffix.lower())
        if loader is None:
            raise ValueError(f"Unsupported file type. Use one of: {', '.join(LOADERS)}")
        try:
            documents = loader(path)
        except Exception as error:  # parser errors differ per loader
            raise ValueError("Could not read the file") from error

        chunks = self.splitter.split_documents(documents)
        if not chunks:
            raise ValueError("No text found in the file")
        for chunk in chunks:
            chunk.metadata["source"] = filename
        # shortcut: random ids, so re-uploading duplicates chunks; use content-hash ids if that matters
        self.vector_store.add_documents(chunks)
        return len(chunks)
