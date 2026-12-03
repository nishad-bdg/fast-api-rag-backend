from dataclasses import dataclass
from pathlib import Path

from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import TextSplitter

from app.services.loaders import LOADERS


@dataclass
class IngestionService:
    vector_store: VectorStore
    splitter: TextSplitter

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
