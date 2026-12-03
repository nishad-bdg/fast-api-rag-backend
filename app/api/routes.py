import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from app.deps import get_ingest_service, get_query_service
from app.schemas import IngestResponse, QueryRequest, QueryResponse
from app.services.ingestion import IngestionService
from app.services.query import QueryService

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# plain `def`: the clients block, so FastAPI runs these in a threadpool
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


@router.post("/query")
def query(
    request: QueryRequest,
    service: Annotated[QueryService, Depends(get_query_service)],
) -> QueryResponse:
    return service.ask(request.question, request.k)
