import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.api.deps import get_ingest_service
from app.schemas.documents import IngestResponse
from app.services.ingestion import IngestionService

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

router = APIRouter(tags=["documents"])


# plain `def`: the clients block, so FastAPI runs this in a threadpool
@router.post("/ingest")
def ingest(
    file: UploadFile,
    service: Annotated[IngestionService, Depends(get_ingest_service)],
) -> IngestResponse:
    if file.size and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    filename = Path(file.filename or "").name
    with tempfile.NamedTemporaryFile() as temp:
        shutil.copyfileobj(file.file, temp)
        temp.flush()
        try:
            chunks = service.ingest(temp.name, filename)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    return IngestResponse(filename=filename, chunks=chunks)
