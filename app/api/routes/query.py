from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import get_query_service
from app.schemas.query import QueryRequest, QueryResponse
from app.services.query import QueryService

router = APIRouter(tags=["query"])


# plain `def`: the clients block, so FastAPI runs this in a threadpool
@router.post("/query")
def query(
    request: QueryRequest,
    service: Annotated[QueryService, Depends(get_query_service)],
) -> QueryResponse:
    return service.ask(request.question, request.k)
