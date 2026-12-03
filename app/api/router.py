from fastapi import APIRouter

from app.api.routes import documents, evaluation, health, query

api_router = APIRouter()
for module in (health, documents, query, evaluation):
    api_router.include_router(module.router)
